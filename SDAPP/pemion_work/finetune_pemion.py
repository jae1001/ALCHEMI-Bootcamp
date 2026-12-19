"""Fine-tune AIMNet2 for the pemion trimers on wB97M-D3(BJ) data (plan step 3b, 17 Dec 2026; ALCHEMI environment).

Trained: only AIMNet2's last energy network (outputs.energy_mlp, 49,537 weights), which maps each atom's 256 features to
an atomic energy. The features, partial charges, all-pairs Coulomb and D3 do not depend on it, so the model changes by
  dE = sum_atoms [mlp_new(a_i) - mlp_base(a_i)],   dF = -d(dE)/dx,
and the targets are the base model's residuals (DFT - base) in energy and forces.

Data
  trimers   every qm/*_def2-tzvp_grad.npz: forces, and energies up to one common constant (all isomers have one formula)
  clusters  interaction energies of the sulfonic acid pairs/trimers/tetramers (msa_cluster_dft.py caches; --cluster-basis)
Loss: ((E - c)/sE)^2 + (F/sF)^2 + (Eint/sI)^2 + a pull towards the base weights; c is refitted in closed form each epoch.

Evaluation: leave-one-group-out. A group is every structure of an isomer linked by all-atom RMSD < 1.5 A or by
relaxation (_rx_ with its starting structure), so no held-out conformer has a near copy in training. With --cluster-cv the
clusters of one acid are predicted from training on the other acid's. Hyperparameters are fixed here, not tuned on folds.

  python finetune_pemion.py --check              # correction route vs the full pipeline, and force finite differences
  python finetune_pemion.py --cv [--epochs N]    # leave-one-group-out -> finetune/cv.json
  python finetune_pemion.py --final              # train on everything -> finetune/energy_mlp.pt
  options: --reg R  --s-e kJ  --no-rx  --suffix S  --device cpu|cuda (GPU: about 3-4 min per fold, CPU: 20-50 min)  --no-clusters  --no-forces  --cluster-basis def2-qzvp  --cluster-cv
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
import pemion_lib as L  # noqa: E402

OUT = WORK / "finetune"
HA_EV, EV_KJ = 27.211386245988, L.EV_TO_KJ
S_F, S_I = 0.10, 2.0 / EV_KJ                         # eV/A, eV (energy scale: --s-e)
REG, LR, SEED = 1e-2, 3e-4, 1


def args_():
    p = argparse.ArgumentParser()
    for f in ("check", "cv", "final", "no-clusters", "no-forces", "cluster-cv"):
        p.add_argument(f"--{f}", action="store_true")
    p.add_argument("--no-rx", action="store_true", help="leave the B97-3c-relaxed structures out of training and test")
    p.add_argument("--reg", type=float, default=REG, help="pull towards the base weights (larger = less overfitting)")
    p.add_argument("--s-e", type=float, default=10.0, help="energy loss scale in kJ/mol (larger = energies weigh less)")
    p.add_argument("--suffix", default="", help="added to the output file names, e.g. _36")
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--cluster-basis", default="def2-tzvp")
    p.add_argument("--max-folds", type=int, default=0)
    p.add_argument("--threads", type=int, default=12)
    return p.parse_args()


# ------------------------------------------------------------------------------------------------ model pieces
def prepared(model, data_list):
    """Batch with the pipeline's neighbor lists."""
    b = L.Batch.from_data_list(data_list)
    for hook in model.make_neighbor_hooks():
        hook(L.DynamicsContext(batch=b, model=model), L.DynamicsStage.BEFORE_COMPUTE)
    return b


def features(aim, batch, grad):
    """Per-atom features (N, 256); with grad=True they stay differentiable with respect to x."""
    inp = aim.adapt_input(batch)
    x = inp["coord"].detach().requires_grad_(grad)
    inp["coord"] = x
    with torch.set_grad_enabled(grad):
        a = aim.model(inp)["aim"][: batch.num_nodes]
    return a, x


def de_atoms(new, base, a):
    return (new(a) - base(a)).squeeze(-1)


class Pemion:
    def __init__(self, a):
        self.a, self.dev = a, a.device
        self.model = L.build_model(a.device)
        self.aim = next(m for m in self.model.modules() if isinstance(m, L.AIMNet2Wrapper))
        for p in self.aim.parameters():
            p.requires_grad_(False)
        self.full_mlp = self.aim.model.outputs["energy_mlp"].mlp      # nn.Sequential used by the pipeline
        self.base = copy.deepcopy(self.full_mlp).eval()

    # ---- data
    def trimers(self):
        rows = []
        for f in sorted((WORK / "qm").glob("*_def2-tzvp_grad.npz")):
            meta = json.loads(f.with_suffix(".json").read_text())
            z = np.load(f)
            sp = json.loads((WORK / "qm" / meta["single_point_json"]).read_text())
            sdf = Path(sp["source_sdf"])
            mol = next(m for m in Chem.SDMolSupplier(str(sdf if sdf.is_absolute() else WORK / sdf), removeHs=False)
                       if m.GetProp("_Name") == sp["name"])
            assert [x.GetSymbol() for x in mol.GetAtoms()] == list(z["symbols"])
            data = L.to_atomic_data(mol, z["positions_A"], self.dev)
            e, frc = L.evaluate_batch(self.model, L.Batch.from_data_list([data]))
            rows.append({"tag": meta["tag"], "word": meta["word"], "pos": z["positions_A"], "data": data,
                         "source": (sp["source_sdf"], sp["name"]),
                         "formula": "".join(sorted(z["symbols"])),
                         "dE": float(z["energy_hartree"]) * HA_EV - float(e[0]),
                         "E_dft": float(z["energy_hartree"]) * HA_EV,
                         "dF": torch.as_tensor(z["forces_eV_A"], device=self.dev).float() - frc.float()})
        assert len({r["formula"] for r in rows}) == 1, "one energy offset needs one formula"
        with torch.no_grad():
            for r in rows:
                r["feat"], _ = features(self.aim, prepared(self.model, [r["data"]]), False)
        return rows

    def clusters(self):
        rows = []
        for acid, pre in (("msa", ""), ("bsa", "bsa_")):
            tag = "" if self.a.cluster_basis == "def2-tzvp" else f"_{self.a.cluster_basis}"
            path = WORK / "msa_diag" / f"{pre}cluster_dft_cache{tag}.json"
            if not path.exists():
                print(f"no {path.name}: {acid} clusters skipped")
                continue
            dft = {k: v["e"] * HA_EV for k, v in json.loads(path.read_text()).items()}
            ms = list(Chem.SDMolSupplier(str(WORK / "msa_diag" / f"{pre}clusters.sdf"), removeHs=False, sanitize=False))
            mono, n1 = ms[0], ms[0].GetNumAtoms()

            def ev(pos):
                m = mono
                for _ in range(len(pos) // n1 - 1):
                    m = Chem.CombineMols(m, mono)
                d = L.to_atomic_data(m, pos, self.dev)
                e, _ = L.evaluate_batch(self.model, L.Batch.from_data_list([d]))
                return float(e[0]), features(self.aim, prepared(self.model, [d]), False)[0]

            for m in ms[1:]:
                name, p = m.GetProp("_Name"), m.GetConformer().GetPositions()
                n = len(p) // n1
                if any(f"{name}|{i}" not in dft for i in range(n)):
                    continue
                frag = [p[i * n1:(i + 1) * n1] for i in range(n)]
                one = [ev(f) for f in frag]
                sets = [((i, j), f"{name}|{i}{j}") for i, j in itertools.combinations(range(n), 2)]
                if n > 2:
                    sets.append((tuple(range(n)), name))
                for idx, key in sets:
                    if key not in dft:
                        continue
                    e, feat = ev(np.vstack([frag[i] for i in idx]))
                    d_int = dft[key] - sum(dft[f"{name}|{i}"] for i in idx)
                    rows.append({"acid": acid, "key": key, "n": len(idx), "DFT": d_int,
                                 "dEint": d_int - (e - sum(one[i][0] for i in idx)),
                                 "feat": torch.cat([feat] + [one[i][1] for i in idx]),
                                 "sign": torch.cat([torch.ones(len(feat))] + [-torch.ones(n1) for _ in idx]).to(self.dev)})
        return rows

    # ---- corrections
    def d_energy(self, mlp, r):
        return de_atoms(mlp, self.base, r["feat"]).double().sum()

    def d_int(self, mlp, r):
        return (de_atoms(mlp, self.base, r["feat"]).double() * r["sign"]).sum()

    def d_energy_forces(self, mlp, r, train):
        feat, x = features(self.aim, prepared(self.model, [r["data"]]), True)
        e = de_atoms(mlp, self.base, feat).double().sum()
        g, = torch.autograd.grad(e, x, create_graph=train)
        return e, -g[: len(feat)]

    # ---- training
    def train(self, tri, clu, epochs, log=False):
        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        mlp = copy.deepcopy(self.base).train()
        for p in mlp.parameters():
            p.requires_grad_(True)
        w0 = [p.detach().clone() for p in mlp.parameters()]
        opt = torch.optim.Adam(mlp.parameters(), lr=LR)
        steps = max(1, epochs * len(tri))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
        tE = torch.tensor([r["dE"] for r in tri], dtype=torch.float64, device=self.dev)
        hist = []
        for ep in range(epochs):
            tot = np.zeros(3)
            for i in rng.permutation(len(tri)):
                r = tri[i]
                # energies of all training trimers (cheap: cached features), offset c eliminated
                res = torch.stack([self.d_energy(mlp, q) for q in tri]) - tE
                le = (((res - res.mean()) / (self.a.s_e / EV_KJ)) ** 2).mean()
                lf = li = torch.zeros((), device=self.dev, dtype=torch.float64)
                if not self.a.no_forces:
                    _, f = self.d_energy_forces(mlp, r, True)
                    lf = (((f - r["dF"]) / S_F) ** 2).mean().double()
                if clu:
                    li = torch.stack([((self.d_int(mlp, q) - q["dEint"]) / S_I) ** 2 for q in clu]).mean()
                reg = sum(((p - w) ** 2).sum() for p, w in zip(mlp.parameters(), w0))
                opt.zero_grad()
                (le + lf + li + self.a.reg * reg).backward()
                torch.nn.utils.clip_grad_norm_(mlp.parameters(), 10.0)
                opt.step()
                sched.step()
                tot += [float(le.detach()), float(lf.detach()), float(li.detach())]
            hist.append((tot / len(tri)).tolist())
            if log and (ep % 5 == 0 or ep == epochs - 1):
                print(f"  epoch {ep:3d}  E {hist[-1][0]:.3f}  F {hist[-1][1]:.3f}  Eint {hist[-1][2]:.3f}", flush=True)
        mlp.eval()
        with torch.no_grad():
            c = float((tE - torch.stack([self.d_energy(mlp, q) for q in tri])).mean())
        return mlp, c, hist


# ------------------------------------------------------------------------------------------------ groups, metrics
def rmsd(p, q):
    a, b = p - p.mean(0), q - q.mean(0)
    u, s, vt = np.linalg.svd(a.T @ b)
    s[-1] *= np.sign(np.linalg.det(u @ vt))
    return float(np.sqrt(max(0.0, ((a ** 2).sum() + (b ** 2).sum() - 2 * s.sum()) / len(p))))


def groups(tri):
    """Connected components within an isomer: RMSD < 1.5 A, or a relaxation and the structure it started from."""
    parent = list(range(len(tri)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    src = {}
    for r in tri:
        f = WORK / "qm" / "relax" / f"{r['tag']}_b973c.json"
        if f.exists():
            d = json.loads(f.read_text())
            src[r["tag"]] = (d["source_sdf"], d["name"])
    for i, j in itertools.combinations(range(len(tri)), 2):
        a, b = tri[i], tri[j]
        if a["word"] == b["word"] and (src.get(a["tag"]) == b["source"] or src.get(b["tag"]) == a["source"]
                                       or rmsd(a["pos"], b["pos"]) < 1.5):
            parent[find(j)] = find(i)
    out = {}
    for i in range(len(tri)):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def force_stats(p, mlp, r):
    _, f = p.d_energy_forces(mlp, r, False)
    return float(r["dF"].abs().mean()), float((r["dF"] - f.detach()).abs().mean())      # MAE before, after (eV/A)


def check(p):
    tri = p.trimers()
    r = tri[0]
    new = copy.deepcopy(p.base)
    torch.manual_seed(0)
    with torch.no_grad():
        for w in new.parameters():
            w.add_(0.01 * w.abs().mean() * torch.randn_like(w))
    e, f = p.d_energy_forces(new, r, False)
    b = L.Batch.from_data_list([r["data"]])
    e0, f0 = L.evaluate_batch(p.model, b)
    old = copy.deepcopy(p.full_mlp.state_dict())
    p.full_mlp.load_state_dict(new.state_dict())
    e1, f1 = L.evaluate_batch(p.model, b)
    p.full_mlp.load_state_dict(old)
    print(f"{r['tag']}: dE correction route {float(e) * EV_KJ:.3f}, full pipeline {float(e1 - e0) * EV_KJ:.3f} kJ/mol; "
          f"max |dF difference| {float((f - (f1 - f0)).abs().max()):.2e} of max |dF| {float(f.abs().max()):.2e} eV/A")
    # d(force loss)/d(weight): autograd against finite difference
    new.requires_grad_(True)
    w = new[0].weight

    def loss():
        _, g = p.d_energy_forces(new, r, True)
        return ((g - r["dF"]) ** 2).mean().double()
    g, = torch.autograd.grad(loss(), w)
    d = g / g.norm()
    h = 3e-2 * float(w.detach().norm()) / 10
    with torch.no_grad():
        w.add_(h * d)
    lp = float(loss())
    with torch.no_grad():
        w.sub_(2 * h * d)
    lm = float(loss())
    print(f"force-loss gradient along itself: autograd {float(g.norm()):.4e}, finite difference {(lp - lm) / (2 * h):.4e}")
    gs = groups(tri)
    print(f"{len(tri)} trimers in {len(gs)} groups: " + "; ".join(", ".join(tri[i]["tag"] for i in g) for g in gs))


def main():
    a = args_()
    torch.set_num_threads(a.threads)
    OUT.mkdir(exist_ok=True)
    p = Pemion(a)
    if a.check:
        check(p)
    if not (a.cv or a.final or a.cluster_cv):
        return
    tri, clu = p.trimers(), [] if a.no_clusters else p.clusters()
    if a.no_rx:
        tri = [r for r in tri if "_rx_" not in r["tag"]]
    gs = groups(tri)
    print(f"{len(tri)} trimers ({len(gs)} groups), {len(clu)} cluster interaction energies", flush=True)
    info = {"label": "fine-tuning of AIMNet2's energy_mlp; residuals = DFT - model", "epochs": a.epochs, "lr": LR,
            "reg": a.reg, "scales_eV": [a.s_e / EV_KJ, S_F, S_I], "seed": SEED, "forces": not a.no_forces,
            "cluster_basis": None if a.no_clusters else a.cluster_basis, "n_trimers": len(tri), "n_groups": len(gs)}
    name = ("_nof" if a.no_forces else "") + ("_noclu" if a.no_clusters else "") + ("_norx" if a.no_rx else "") + a.suffix
    if a.cv:
        rows = []
        for k, g in enumerate(gs[: a.max_folds or None]):
            t0 = time.time()
            tr = [tri[i] for i in range(len(tri)) if i not in g]
            mlp, c, hist = p.train(tr, clu, a.epochs)
            with torch.no_grad():
                fit = np.array([float(p.d_energy(mlp, r)) + c - r["dE"] for r in tr]) * EV_KJ
            print(f"fold {k}: training structures, E RMSE {np.sqrt((fit ** 2).mean()):.1f} kJ/mol", flush=True)
            c0 = float(np.mean([r["dE"] for r in tr]))                     # base model with its own best offset
            for i in g:
                r = tri[i]
                with torch.no_grad():
                    e = float(p.d_energy(mlp, r))
                fb, fa = force_stats(p, mlp, r)
                rows.append({"tag": r["tag"], "word": r["word"], "fold": k, "E_dft_eV": r["E_dft"],
                             "E_err_base_kJ": (c0 - r["dE"]) * EV_KJ, "E_err_ft_kJ": (e + c - r["dE"]) * EV_KJ,
                             "F_mae_base": fb, "F_mae_ft": fa,
                             "E_train_rmse_kJ": float(np.sqrt((fit ** 2).mean()))})
                print(f"fold {k}: {r['tag']:18s} E error {rows[-1]['E_err_base_kJ']:+7.1f} -> {rows[-1]['E_err_ft_kJ']:+7.1f} "
                      f"kJ/mol, F MAE {fb:.3f} -> {fa:.3f} eV/A  ({time.time() - t0:.0f} s)", flush=True)
            (OUT / f"cv{name}.json").write_text(json.dumps({**info, "rows": rows}, indent=1))
        eb, ef = (np.array([r[k] for r in rows]) for k in ("E_err_base_kJ", "E_err_ft_kJ"))
        print(f"held out: E RMSE {np.sqrt((eb ** 2).mean()):.1f} -> {np.sqrt((ef ** 2).mean()):.1f} kJ/mol; F MAE "
              f"{np.mean([r['F_mae_base'] for r in rows]):.3f} -> {np.mean([r['F_mae_ft'] for r in rows]):.3f} eV/A")
        # ranking: errors of energy differences between conformers of one isomer, relaxed and unrelaxed kept apart
        for kind in ("unrelaxed", "relaxed"):
            ix = [i for i, r in enumerate(rows) if ("_rx_" in r["tag"]) == (kind == "relaxed")]
            pr = [(i, j) for i, j in itertools.combinations(ix, 2) if rows[i]["word"] == rows[j]["word"]]
            if pr:
                g = [np.sqrt(np.mean([(e[i] - e[j]) ** 2 for i, j in pr])) for e in (eb, ef)]
                print(f"ranking, {kind}: RMS error of {len(pr)} same-isomer gaps {g[0]:.1f} -> {g[1]:.1f} kJ/mol")
    if a.cluster_cv:
        for held in ("msa", "bsa"):
            mlp, _, _ = p.train(tri, [q for q in clu if q["acid"] != held], a.epochs)
            te = [q for q in clu if q["acid"] == held]
            with torch.no_grad():
                b = np.array([q["dEint"] for q in te]) * EV_KJ
                f = np.array([q["dEint"] - float(p.d_int(mlp, q)) for q in te]) * EV_KJ
            print(f"{held} clusters held out: interaction-energy MAE {np.abs(b).mean():.1f} -> {np.abs(f).mean():.1f} kJ/mol")
    if a.final:
        mlp, c, hist = p.train(tri, clu, a.epochs, log=True)
        torch.save({"energy_mlp": mlp.state_dict(), "offset_eV": c, "info": {**info, "history": hist,
                    "tags": [r["tag"] for r in tri]}}, OUT / f"energy_mlp{name}.pt")


if __name__ == "__main__":
    main()
