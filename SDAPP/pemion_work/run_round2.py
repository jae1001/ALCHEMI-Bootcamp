#!/usr/bin/env python3
"""Round 2 of the joint-torsion search (after production/analysis showed every low basin found only once).

Per isomer, 256 new starts:
  * hop    128 local perturbations of the 16 lowest round-1 basins (production/analysis/basins.csv), 8 per basin.
           Each copy: all six bridge torsions (bridge_1 and bridge_2) kicked by a random 20-40 deg in a random
           direction; 2-4 randomly chosen SO3H groups rotated rigidly by +-120 deg about their C-S bond, and the
           acid H of each turned by 0 or +-120 deg about its S-O bond. Relaxed without restraint.
           Not independent of round 1 (it starts from round-1 minima): it tests rediscovery and refines basins.
  * sobol2 128 scrambled-Sobol bridge_1 triplets (new scramble seed) on 4 NEW spectator backgrounds (new ETKDGv3
           seeds), with the same restrained pre-relaxation as round 1. This is the first fresh independent round
           of guideline section 9.
Both families then take the round-1 unrestrained protocol: FIRE2 to 0.02 eV/A (cap 2000), L-BFGS to 0.002 eV/A
(cap 10000), refilled batches of 64; acceptance from a fresh physical-energy call and the chemical-state check.
Starts with two heavy atoms closer than 1.0 A are rejected and recorded, as in round 1.

The engines below are copied unchanged from run_study.py (which stays as the record of round 1).
Output: production_round2/ (chunks/, status.json, run.log, minima_round2.csv/.sdf). Restart skips finished chunks.
Run:  python run_round2.py      (or --test for a tiny end-to-end check into production_round2_test/)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from multiprocessing import get_context
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))

ISOMERS = {"pppppp": "isomer_01", "mmmmmm": "isomer_36", "pmpmpm": "isomer_19"}
SETTINGS = {
    "hop_basins": 16, "hop_copies": 8, "hop_kick_deg": [20.0, 40.0], "hop_acid_groups": [2, 4],
    "hop_seed_base": 34_000_000,
    "sobol_points": 128, "sobol_backgrounds": 4, "background_seed_base": 35_000_000, "sobol_seed_base": 36_000_000,
    "kappa_eV": 0.5, "restrained_fmax": 0.05, "restrained_steps": 1000,
    "fire_fmax": 0.02, "fire_steps": 2000, "final_fmax": 0.002, "final_steps": 10000,
    "chunk_size": 256, "batch_size": 64, "refill_every": 10,
}


def log(msg):
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC] {msg}", flush=True)


def rotate_side(pos, mol, b, c, angle, L):
    """Rotate c's side of the acyclic bond b-c rigidly by `angle` (rad) about the b->c axis."""
    from scipy.spatial.transform import Rotation
    pos = np.array(pos, dtype=float)
    axis = pos[c] - pos[b]
    side = L.moving_side(mol, b, c)
    pos[side] = Rotation.from_rotvec(angle * axis / np.linalg.norm(axis)).apply(pos[side] - pos[b]) + pos[b]
    return pos


def acid_groups(mol):
    """(ring C, S, [(O, H)] for the acid O) for every SO3H group."""
    out = []
    for a in mol.GetAtoms():
        if a.GetSymbol() != "S":
            continue
        c = next(n.GetIdx() for n in a.GetNeighbors() if n.GetSymbol() == "C")
        oh = [(o.GetIdx(), h.GetIdx()) for o in a.GetNeighbors() if o.GetSymbol() == "O"
              for h in o.GetNeighbors() if h.GetSymbol() == "H"]
        out.append((c, a.GetIdx(), oh))
    return out


def hop(pos, mol, charts, groups, rng, S, L):
    """One local perturbation; returns new positions and a description for the record."""
    lo, hi = S["hop_kick_deg"]
    kicks = {}
    for bname in ("bridge_1", "bridge_2"):
        q = charts[bname]
        now = np.radians(L.torsions_deg(pos, q))
        k = rng.uniform(lo, hi, 3) * rng.choice([-1.0, 1.0], 3)
        pos = L.set_chart(pos, mol, q, now + np.radians(k))
        kicks[bname] = k
    n = int(rng.integers(S["hop_acid_groups"][0], S["hop_acid_groups"][1] + 1))
    picked = rng.choice(len(groups), n, replace=False)
    for g in picked:
        c, s, oh = groups[g]
        pos = rotate_side(pos, mol, c, s, np.radians(rng.choice([-120.0, 120.0])), L)
        for o, _h in oh:
            pos = rotate_side(pos, mol, s, o, np.radians(rng.choice([-120.0, 0.0, 120.0])), L)
    desc = {f"kick_{b}_phi{i + 1}": round(float(v), 1) for b, k in kicks.items() for i, v in enumerate(k)}
    desc["acid_groups_turned"] = ";".join(str(mol.GetAtomWithIdx(groups[g][1]).GetAtomMapNum()) for g in sorted(picked))
    return pos, desc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="tiny end-to-end run into production_round2_test/")
    args = ap.parse_args()
    S = dict(SETTINGS)
    out = WORK / ("production_round2_test" if args.test else "production_round2")
    if args.test:
        S.update(hop_basins=1, hop_copies=2, sobol_points=2, sobol_backgrounds=1, restrained_steps=40,
                 fire_steps=60, final_steps=60, chunk_size=6, batch_size=4)
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    n_workers = max(1, (os.cpu_count() or 2) - 2)

    import pemion_lib as L
    pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("fork"))
    bg_jobs = [(w, S["background_seed_base"] + 1000 * int(iso[-2:]) + k)
               for w, iso in ISOMERS.items() for k in range(S["sobol_backgrounds"])]
    bg_futures = [pool.submit(L.embed, j) for j in bg_jobs]

    import pandas as pd
    import torch
    from nvalchemi.data import Batch
    from nvalchemi.data.datapipes import InMemoryDataset
    from nvalchemi.dynamics import FIRE2, LBFGS, ConvergenceHook, DynamicsStage, FusedStage, SizeAwareSampler
    from rdkit import Chem
    from scipy.stats import qmc
    sys.path.insert(0, str((WORK.parent.parent / "notebooks").resolve()))
    from helpers import agent07 as course07

    device = torch.device("cuda")
    model = L.build_model(device)
    mols = {w: L.with_h(w) for w in ISOMERS}
    charts = {w: {b: L.chart_quartets(L.load_meta(iso), L.map_index(mols[w]), b) for b in ("bridge_1", "bridge_2")}
              for w, iso in ISOMERS.items()}
    n_atoms = mols["pppppp"].GetNumAtoms()
    status_path = out / "status.json"
    t_start = time.time()
    log(f"start: {'TEST ' if args.test else ''}round 2 of {list(ISOMERS)}; settings {json.dumps(S)}; output {out}")

    def write_status(**kw):
        st = json.loads(status_path.read_text()) if status_path.exists() else {}
        st.update(kw, updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), pid=os.getpid())
        status_path.write_text(json.dumps(st, indent=2) + "\n")

    # ------------------------------------------------------------------- engines (unchanged from run_study.py)
    def run_restrained(datas, words, targets_rad):
        pos_out, bias_out = [], []
        for s in range(0, len(datas), S["batch_size"]):
            b = Batch.from_data_list(datas[s:s + S["batch_size"]]).to(device)
            hook = L.TorsionRestraint([charts[w]["bridge_1"] for w in words[s:s + S["batch_size"]]],
                                      targets_rad[s:s + S["batch_size"]], kappa=S["kappa_eV"])
            fire = FIRE2(model=model, dt=0.1, n_steps=S["restrained_steps"],
                         convergence_hook=ConvergenceHook.from_fmax(S["restrained_fmax"]), device_type="cuda")
            stage = FusedStage(sub_stages=[(0, fire)], device_type="cuda")
            for h in model.make_neighbor_hooks():
                stage.register_hook(h)
            stage.register_hook(hook)
            with stage:
                b = stage.run(b, n_steps=S["restrained_steps"] + 5)
            ptr = b.batch_ptr.long().tolist()
            p = b.positions.detach().cpu().double().numpy()
            pos_out += [p[ptr[g]:ptr[g + 1]] for g in range(b.num_graphs)]
            bias_out += list(hook.last_bias)
        return pos_out, bias_out

    def run_unrestrained(datas):
        n = len(datas)
        steps = torch.zeros(2, n, dtype=torch.long, device=device)

        class StepCount:
            stage = DynamicsStage.AFTER_STEP
            frequency = 1

            def __init__(self, which):
                self.which = which

            def __call__(self, ctx, stage):
                m = ctx.batch.num_graphs
                ids = ctx.batch.simulation_id.reshape(-1)[:m].long()
                act = ctx.active_graph_mask
                steps[self.which].index_add_(0, ids, torch.ones_like(ids) if act is None else act[:m].long())

        waiting = InMemoryDataset(Batch.from_data_list(datas).to(device), device=device)
        sampler = SizeAwareSampler(waiting, max_batch_size=S["batch_size"], max_atoms=S["batch_size"] * n_atoms)
        sink = course07.CudaCompletionSink(capacity=n, device=device)
        fire = FIRE2(model=model, dt=0.1, n_steps=S["fire_steps"],
                     convergence_hook=ConvergenceHook.from_fmax(S["fire_fmax"]), device_type="cuda")
        lbfgs = LBFGS(model=model, n_steps=S["final_steps"],
                      convergence_hook=ConvergenceHook.from_fmax(S["final_fmax"]), device_type="cuda")
        fire.register_hook(StepCount(0))
        lbfgs.register_hook(StepCount(1))
        fused = FusedStage(sub_stages=[(0, fire), (1, lbfgs)], sampler=sampler, sinks=[sink],
                           refill_frequency=S["refill_every"], device_type="cuda")
        for h in model.make_neighbor_hooks():
            fused.register_hook(h)
        with fused:
            fused.run(n_steps=n * (S["fire_steps"] + S["final_steps"]) + 100)
        done = sink.read()
        done = [done] if isinstance(done, Batch) else list(done)
        result = {}
        for b in done:
            ptr = b.batch_ptr.long().tolist()
            p = b.positions.detach().cpu().double().numpy()
            ids = b.simulation_id.reshape(-1)[:b.num_graphs].long().tolist()
            for g, i in enumerate(ids):
                result[i] = p[ptr[g]:ptr[g + 1]]
        return {i: (result.get(i), int(steps[0, i]), int(steps[1, i])) for i in range(n)}

    def to_mol(word, p, name):
        m = Chem.Mol(mols[word])
        conf = Chem.Conformer(m.GetNumAtoms())
        for i, xyz in enumerate(p):
            conf.SetAtomPosition(i, xyz.tolist())
        m.RemoveAllConformers()
        m.AddConformer(conf, assignId=True)
        m.SetProp("_Name", name)
        return m

    def finish(records, positions):
        rows, out_mols = [], []
        ok = [k for k, p in enumerate(positions) if p is not None]
        energy, fmax = {}, {}
        for s in range(0, len(ok), S["batch_size"]):
            ids = ok[s:s + S["batch_size"]]
            b = Batch.from_data_list([L.to_atomic_data(mols[records[k]["word"]], positions[k], device) for k in ids])
            e, f = L.evaluate_batch(model, b)
            fm = L.per_graph_fmax(b, f)
            for j, k in enumerate(ids):
                energy[k], fmax[k] = float(e[j]), float(fm[j])
        for k, r in enumerate(records):
            row = dict(r)
            p = positions[k]
            if p is None:
                row.update(status="lost_in_run")
                rows.append(row)
                continue
            state = L.chemical_state(mols[r["word"]], p)
            conv = fmax[k] <= S["final_fmax"]
            row.update(energy_eV=energy[k], fmax_eV_A=fmax[k], chemical_state=state,
                       exit_reason="converged" if conv else ("step_cap" if r.get("lbfgs_steps", 0) >= S["final_steps"]
                                                              else "not_converged"),
                       status="minimised_provisional" if conv and state == "intact" else
                       ("changed_microstate" if state != "intact" else "unconverged"))
            for bname in ("bridge_1", "bridge_2"):
                ang = L.torsions_deg(p, charts[r["word"]][bname])
                row.update({f"{bname}_phi{i + 1}": round(float(a), 2) for i, a in enumerate(ang)})
            rows.append(row)
            m = to_mol(r["word"], p, r["start_id"])
            for key in ("isomer_id", "word", "family", "energy_eV", "fmax_eV_A", "exit_reason", "chemical_state", "status"):
                m.SetProp(key, str(row[key]))
            m.SetProp("MODEL", L.MODEL_ID + "; AIMNet2+Coulomb+D3, provisional (no quantum reference)")
            out_mols.append(m)
        return rows, out_mols

    # ------------------------------------------------------------------- new backgrounds
    bg_file = out / "backgrounds.sdf"
    backgrounds = {w: [] for w in ISOMERS}
    if bg_file.exists():
        for m in Chem.SDMolSupplier(str(bg_file), removeHs=False):
            backgrounds[m.GetProp("word")].append(m.GetConformer().GetPositions())
        log(f"backgrounds: loaded {sum(map(len, backgrounds.values()))} from {bg_file.name}")
    else:
        emb = [f.result() for f in bg_futures]
        fails = [(w, s) for w, s, cid, p, _ in emb if p is None]
        if fails:
            raise RuntimeError(f"background embedding failed: {fails}")
        datas = [L.to_atomic_data(mols[w], p, device, simulation_id=k) for k, (w, s, cid, p, _) in enumerate(emb)]
        saved = dict(S)
        S.update(final_fmax=S["fire_fmax"], final_steps=S["fire_steps"])
        res = run_unrestrained(datas)
        S.update(final_fmax=saved["final_fmax"], final_steps=saved["final_steps"])
        writer = Chem.SDWriter(str(bg_file))
        writer.SetForceV3000(True)
        for k, (w, s, *_rest) in enumerate(emb):
            p = res[k][0]
            if p is None:
                raise RuntimeError(f"background {w} {s} did not come back from the run")
            backgrounds[w].append(p)
            m = to_mol(w, p, f"{w}_background2_{s}")
            m.SetProp("word", w)
            m.SetProp("rng_seed", str(s))
            writer.write(m)
        writer.close()
        log(f"backgrounds: {len(emb)} new ones embedded and relaxed to {S['fire_fmax']} eV/A -> {bg_file.name}")
    pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------- the start list
    prod = WORK / "production"
    basins = pd.read_csv(prod / "analysis" / "basins.csv")
    need = set(basins[basins["rank"] < S["hop_basins"]].representative)
    r1 = {m.GetProp("_Name"): m.GetConformer().GetPositions()
          for m in Chem.SDMolSupplier(str(prod / "minima_all.sdf"), removeHs=False) if m.GetProp("_Name") in need}
    starts = []
    for w, iso in ISOMERS.items():
        groups = acid_groups(mols[w])
        for b in basins[(basins.word == w) & (basins["rank"] < S["hop_basins"])].itertuples():
            for c in range(S["hop_copies"]):
                seed = S["hop_seed_base"] + 1000 * int(iso[-2:]) + 10 * int(b.rank) + c
                p, desc = hop(r1[b.representative], mols[w], charts[w], groups, np.random.default_rng(seed), S, L)
                starts.append({"word": w, "isomer_id": iso, "family": "hop", "parent_basin": b.basin_id,
                               "parent_rel_kJ_mol": round(float(b.rel_kJ_mol), 3), "rng_seed": seed,
                               "start_id": f"{w}_hop_{b.basin_id.split('_')[-1]}_{c}", "_pos": p, **desc})
        sob = qmc.Sobol(d=3, scramble=True, seed=S["sobol_seed_base"] + int(iso[-2:]))
        pts = -180.0 + 360.0 * sob.random(S["sobol_points"])
        for k, t in enumerate(pts):
            starts.append({"word": w, "isomer_id": iso, "family": "sobol2", "background": k % S["sobol_backgrounds"],
                           "target_deg": tuple(float(x) for x in t), "sobol_seed": S["sobol_seed_base"] + int(iso[-2:]),
                           "start_id": f"{w}_sobol2_bg{k % S['sobol_backgrounds']}_{k:05d}"})
    chunks = [starts[i:i + S["chunk_size"]] for i in range(0, len(starts), S["chunk_size"])]
    write_status(state="running", n_starts=len(starts), n_chunks=len(chunks), settings=S)
    log(f"starts: {len(starts)} in {len(chunks)} chunks ({sum(s['family'] == 'hop' for s in starts)} hop, "
        f"{sum(s['family'] == 'sobol2' for s in starts)} sobol2)")

    t_chunks = []
    for ci, chunk in enumerate(chunks):
        csv_path = out / "chunks" / f"chunk_{ci:03d}.csv"
        if csv_path.exists():
            log(f"chunk {ci}: already done, skipped")
            continue
        t0 = time.time()
        records, positions = [], []
        for st in chunk:
            r = {k: v for k, v in st.items() if k not in ("target_deg", "_pos")}
            if st["family"] == "hop":
                p = st["_pos"]
            else:
                tgt = np.radians(st["target_deg"])
                p = L.set_chart(backgrounds[st["word"]][st["background"]], mols[st["word"]], charts[st["word"]]["bridge_1"], tgt)
                r.update({f"target_phi{i + 1}": round(t, 2) for i, t in enumerate(st["target_deg"])})
            act = L.torsions_deg(p, charts[st["word"]]["bridge_1"])
            r.update({f"start_phi{i + 1}": round(float(a), 2) for i, a in enumerate(act)})
            bad = L.impossible(mols[st["word"]], p)
            r["start_state"] = "rejected_impossible" if bad else "ok"
            positions.append(None if bad else p)
            records.append(r)
        idx_r = [k for k, r in enumerate(records) if r["family"] == "sobol2" and positions[k] is not None]
        if idx_r:
            datas = [L.to_atomic_data(mols[records[k]["word"]], positions[k], device) for k in idx_r]
            tg = [np.radians([records[k][f"target_phi{i + 1}"] for i in range(3)]) for k in idx_r]
            p_r, bias = run_restrained(datas, [records[k]["word"] for k in idx_r], tg)
            for j, k in enumerate(idx_r):
                act = L.torsions_deg(p_r[j], charts[records[k]["word"]]["bridge_1"])
                records[k].update({f"restrained_phi{i + 1}": round(float(a), 2) for i, a in enumerate(act)})
                records[k]["restrained_bias_eV"] = float(bias[j])
                positions[k] = p_r[j]
        idx_u = [k for k in range(len(records)) if positions[k] is not None]
        datas = [L.to_atomic_data(mols[records[k]["word"]], positions[k], device, simulation_id=j) for j, k in enumerate(idx_u)]
        res = run_unrestrained(datas) if datas else {}
        final = [None] * len(records)
        for j, k in enumerate(idx_u):
            p, n1, n2 = res[j]
            final[k] = p
            records[k].update(fire_steps=n1, lbfgs_steps=n2)
        rows, out_mols = finish(records, final)
        for k, r in enumerate(rows):
            if positions[k] is None and r.get("status") == "lost_in_run":
                r["status"] = r["start_state"]
        pd.DataFrame(rows).to_csv(csv_path.with_suffix(".tmp"), index=False)
        writer = Chem.SDWriter(str(out / "chunks" / f"chunk_{ci:03d}.sdf"))
        writer.SetForceV3000(True)
        for m in out_mols:
            writer.write(m)
        writer.close()
        csv_path.with_suffix(".tmp").rename(csv_path)
        dt = time.time() - t0
        t_chunks.append(dt)
        left = sum(not (out / "chunks" / f"chunk_{j:03d}.csv").exists() for j in range(len(chunks)))
        d = pd.DataFrame(rows)
        acc = int((d.status == "minimised_provisional").sum())
        log(f"chunk {ci}: {len(rows)} starts ({', '.join(f'{k} {v}' for k, v in d.family.value_counts().items())}) "
            f"in {dt / 60:.1f} min; accepted {acc}, other {d.status.value_counts().drop('minimised_provisional', errors='ignore').to_dict()}; "
            f"{left} chunks left, about {left * np.mean(t_chunks) / 3600:.1f} h")
        write_status(chunks_done=len(chunks) - left, last_chunk=ci, last_chunk_minutes=round(dt / 60, 1),
                     eta_hours=round(left * np.mean(t_chunks) / 3600, 2))

    allrows = pd.concat([pd.read_csv(out / "chunks" / f"chunk_{j:03d}.csv") for j in range(len(chunks))], ignore_index=True)
    allrows.to_csv(out / "minima_round2.csv", index=False)
    writer = Chem.SDWriter(str(out / "minima_round2.sdf"))
    writer.SetForceV3000(True)
    for j in range(len(chunks)):
        for m in Chem.SDMolSupplier(str(out / "chunks" / f"chunk_{j:03d}.sdf"), removeHs=False):
            writer.write(m)
    writer.close()
    log("finished; per isomer, family and status:\n" + allrows.groupby(["word", "family", "status"]).size().unstack(fill_value=0).to_string())
    write_status(state="finished", hours=round((time.time() - t_start) / 3600, 2),
                 accepted=int((allrows.status == "minimised_provisional").sum()))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FAILED:\n" + traceback.format_exc())
        sys.exit(1)
