#!/usr/bin/env python3
"""Basin hopping for the three pilot isomers: parallel Metropolis chains on the AIMNet2 + Coulomb + D3 surface.

Why: rounds 1-2 showed that independent restarts and one-shot hops land in a new basin almost every time and that the
lowest energy still fell by 30-49 kJ/mol between rounds, so the search needs chains that keep descending.

Chains: per isomer, CHAINS chains start from the CHAINS lowest distinct basins of rounds 1+2
(production_round2/analysis/basins.csv). Every iteration each chain proposes one move from its current minimum:
  * acid move (probability P_ACID): 1-2 random SO3H groups turned rigidly by +-120 deg about C-S, the acid H of
    each turned by 0/+-120 deg about S-O (re-arranges the acid hydrogen-bond network, which decides most of the energy);
  * torsion move: 1-3 of the six bridge torsions kicked by a random 10-15 deg (smaller than round 2's 20-40 deg).
Proposals with heavy atoms closer than 1.0 A are re-drawn (up to 10 tries). All proposals of an iteration are relaxed
together with the production protocol (FIRE2 to 0.02 eV/A, L-BFGS to 0.002 eV/A, refilled batches of 64). A relaxed
minimum is a candidate only if it converged and its chemical state is intact; the chain then moves to it with
probability min(1, exp(-dE/kT)), kT = 5 kJ/mol. Every converged, intact minimum is kept in the catalogue, accepted or
not. Seeds: numpy SeedSequence([SEED, isomer number, chain, iteration]), so any step can be re-drawn exactly
(the relaxations themselves are not bit-reproducible on the GPU, as found in the pilot).

Output (bh/ unless --out): iter_NNN.csv + iter_NNN.sdf.gz (gzip, V3000) per iteration, state.npz (chain positions, current and best
energies), state.json, status.json, run.log. A restart continues from the last finished iteration.
Run:  python run_bh.py --iterations N        (total iterations; re-run with a larger N to extend)
      python run_bh.py --test                tiny end-to-end check into bh_test/
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))

ISOMERS = {"pppppp": "isomer_01", "mmmmmm": "isomer_36", "pmpmpm": "isomer_19"}
SETTINGS = {
    "chains": 64, "kT_kJ": 5.0, "p_acid": 0.5, "acid_groups": [1, 2], "torsions": [1, 3], "kick_deg": [10.0, 15.0],
    "proposal_tries": 10, "seed": 37_000_000,
    "fire_fmax": 0.02, "fire_steps": 2000, "final_fmax": 0.002, "final_steps": 10000,
    "batch_size": 64, "refill_every": 10,
}
EV = 96.48533212


def log(msg):
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC] {msg}", flush=True)


def propose(pos, mol, charts, groups, rng, S, L, R2):
    """One move from `pos`; returns (positions, description)."""
    if rng.random() < S["p_acid"]:
        n = int(rng.integers(S["acid_groups"][0], S["acid_groups"][1] + 1))
        picked = sorted(rng.choice(len(groups), n, replace=False))
        for g in picked:
            c, s, oh = groups[g]
            pos = R2.rotate_side(pos, mol, c, s, np.radians(rng.choice([-120.0, 120.0])), L)
            for o, _h in oh:
                pos = R2.rotate_side(pos, mol, s, o, np.radians(rng.choice([-120.0, 0.0, 120.0])), L)
        return pos, "acid:" + ";".join(str(mol.GetAtomWithIdx(groups[g][1]).GetAtomMapNum()) for g in picked)
    quartets = np.vstack([charts["bridge_1"], charts["bridge_2"]])
    n = int(rng.integers(S["torsions"][0], S["torsions"][1] + 1))
    picked = sorted(rng.choice(6, n, replace=False))
    kicks = rng.uniform(*S["kick_deg"], n) * rng.choice([-1.0, 1.0], n)
    for t, k in zip(picked, kicks):
        now = np.radians(L.torsions_deg(pos, quartets[t:t + 1]))[0]
        pos = L.set_torsion(pos, mol, quartets[t], now + np.radians(k))
    return pos, "torsion:" + ";".join(f"b{1 + t // 3}phi{1 + t % 3}{k:+.1f}" for t, k in zip(picked, kicks))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=1, help="total number of iterations (resumes)")
    ap.add_argument("--out", default="bh")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    S = dict(SETTINGS)
    out = WORK / ("bh_test" if args.test else args.out)
    if args.test:
        S.update(chains=2, fire_steps=60, final_steps=60, batch_size=4)
        args.iterations = 2
    out.mkdir(parents=True, exist_ok=True)

    import pandas as pd
    import torch
    from rdkit import Chem
    import engines as E
    import pemion_lib as L
    import run_round2 as R2

    device = torch.device("cuda")
    model = L.build_model(device)
    mols = {w: L.with_h(w) for w in ISOMERS}
    charts = {w: {b: L.chart_quartets(L.load_meta(iso), L.map_index(mols[w]), b) for b in ("bridge_1", "bridge_2")}
              for w, iso in ISOMERS.items()}
    groups = {w: R2.acid_groups(mols[w]) for w in ISOMERS}
    n_atoms = mols["pppppp"].GetNumAtoms()
    words = list(ISOMERS)
    C = S["chains"]

    def write_json(path, d):
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(d, indent=2) + "\n")
        tmp.rename(path)

    # ------------------------------------------------------------------ state: start or resume
    state_npz, state_json = out / "state.npz", out / "state.json"
    if state_json.exists():
        st = json.loads(state_json.read_text())
        z = np.load(state_npz)
        cur_pos, cur_e, best_pos, best_e = z["cur_pos"], z["cur_e"], z["best_pos"], z["best_e"]
        start_iter = st["iterations_done"]
        ref_e = np.array(st["reference_eV"])
        log(f"resume: {start_iter} iterations done; continuing to {args.iterations}")
    else:
        r2 = WORK / "production_round2"
        basins = pd.read_csv(r2 / "analysis" / "basins.csv")
        pick = basins[basins["rank"] < C].sort_values(["word", "rank"])
        need = set(pick.representative)
        pos_by_name = {}
        for f in (WORK / "production" / "minima_all.sdf", r2 / "minima_round2.sdf"):
            for m in Chem.SDMolSupplier(str(f), removeHs=False):
                if m.GetProp("_Name") in need:
                    pos_by_name[m.GetProp("_Name")] = m.GetConformer().GetPositions()
        cur_pos = np.zeros((len(words), C, n_atoms, 3))
        cur_e = np.zeros((len(words), C))
        for wi, w in enumerate(words):
            sub = pick[pick.word == w].reset_index(drop=True)
            for c in range(C):
                cur_pos[wi, c] = pos_by_name[sub.representative[c]]
                cur_e[wi, c] = sub.energy_eV[c]
        best_pos, best_e = cur_pos.copy(), cur_e.copy()
        ref_e = cur_e.min(axis=1)                         # lowest energy of rounds 1+2, per isomer
        start_iter = 0
        write_json(out / "chain_starts.json", {w: list(pick[pick.word == w].basin_id) for w in words})
        log(f"start: {len(words)} isomers x {C} chains from the lowest basins of rounds 1+2; settings {json.dumps(S)}")
    write_json(out / "status.json", {"state": "running", "iterations_target": args.iterations,
                                      "iterations_done": start_iter, "settings": S, "pid": os.getpid(),
                                      "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})

    t_iters = []
    for it in range(start_iter, args.iterations):
        t0 = time.time()
        props, rows = [], []
        for wi, w in enumerate(words):
            iso_n = int(ISOMERS[w][-2:])
            for c in range(C):
                rng = np.random.default_rng(np.random.SeedSequence([S["seed"], iso_n, c, it]))
                for tries in range(1, S["proposal_tries"] + 1):
                    p, move = propose(cur_pos[wi, c].copy(), mols[w], charts[w], groups[w], rng, S, L, R2)
                    if not L.impossible(mols[w], p):
                        break
                else:
                    p = None
                props.append((wi, c, p))
                rows.append({"iteration": it, "word": w, "isomer_id": ISOMERS[w], "chain": c, "move": move,
                             "tries": tries, "e_current_eV": cur_e[wi, c]})
        live = [k for k, (_, _, p) in enumerate(props) if p is not None]
        datas = [L.to_atomic_data(mols[words[props[k][0]]], props[k][2], device, simulation_id=j)
                 for j, k in enumerate(live)]
        res = E.run_unrestrained(model, datas, S, n_atoms, device)
        relaxed = {k: res[j] for j, k in enumerate(live)}
        ok = [k for k in live if relaxed[k][0] is not None]
        energy, fmax = E.evaluate(model, [mols[words[props[k][0]]] for k in ok], [relaxed[k][0] for k in ok], S, device)
        efm = {k: (e, f) for k, e, f in zip(ok, energy, fmax)}

        sdf_gz = gzip.open(out / f"iter_{it:03d}.sdf.gz", "wt")
        writer = Chem.SDWriter(sdf_gz)
        writer.SetForceV3000(True)
        for k, (wi, c, _) in enumerate(props):
            r = rows[k]
            w = words[wi]
            r["start_id"] = f"{w}_bh_c{c:02d}_i{it:03d}"
            if k not in efm:
                r.update(status="no_proposal" if props[k][2] is None else "lost_in_run", accepted=False)
                continue
            p = relaxed[k][0]
            e, f = efm[k]
            state = L.chemical_state(mols[w], p)
            conv = f <= S["final_fmax"]
            status = "minimised_provisional" if conv and state == "intact" else (
                "changed_microstate" if state != "intact" else "unconverged")
            de = (e - cur_e[wi, c]) * EV
            accept = status == "minimised_provisional" and (de <= 0 or rng_accept(S, ISOMERS[w], c, it) < np.exp(-de / S["kT_kJ"]))
            r.update(energy_eV=e, fmax_eV_A=f, chemical_state=state, status=status, dE_kJ_mol=de, accepted=bool(accept),
                     fire_steps=relaxed[k][1], lbfgs_steps=relaxed[k][2], family="bh",
                     **{f"{b}_phi{i + 1}": round(float(a), 2) for b in ("bridge_1", "bridge_2")
                        for i, a in enumerate(L.torsions_deg(p, charts[w][b]))})
            if status == "minimised_provisional":
                writer.write(E.to_mol(mols[w], p, r["start_id"], {k2: r[k2] for k2 in
                                      ("isomer_id", "word", "family", "energy_eV", "fmax_eV_A", "status", "chain", "iteration")}))
            if accept:
                cur_pos[wi, c], cur_e[wi, c] = p, e
                if e < best_e[wi, c]:
                    best_pos[wi, c], best_e[wi, c] = p, e
        writer.close()
        sdf_gz.close()
        d = pd.DataFrame(rows)
        d.to_csv(out / f"iter_{it:03d}.csv", index=False)
        tmp = out / "state.tmp.npz"
        np.savez(tmp, cur_pos=cur_pos, cur_e=cur_e, best_pos=best_pos, best_e=best_e)
        tmp.rename(state_npz)
        write_json(state_json, {"iterations_done": it + 1, "words": words, "chains": C,
                                "reference_eV": [float(x) for x in ref_e]})
        dt = time.time() - t0
        t_iters.append(dt)
        good = d[d.status == "minimised_provisional"]
        summary = "; ".join(
            f"{w} accepted {int(d[d.word == w].accepted.sum())}/{C}, best {(best_e[wi].min() - ref_e[wi]) * EV:+.1f} kJ/mol "
            f"vs rounds 1+2" for wi, w in enumerate(words))
        steps = (good.fire_steps + good.lbfgs_steps)
        log(f"iteration {it}: {len(d)} proposals in {dt / 60:.1f} min ({dt / max(len(live), 1):.1f} s per relaxation); "
            f"status {d.status.value_counts().to_dict()}; median steps {steps.median():.0f}; "
            f"proposal tries > 1: {int((d.tries > 1).sum())}; {summary}")
        write_json(out / "status.json", {"state": "running", "iterations_target": args.iterations,
                                          "iterations_done": it + 1, "last_iteration_minutes": round(dt / 60, 2),
                                          "eta_hours": round((args.iterations - it - 1) * np.mean(t_iters) / 3600, 2),
                                          "settings": S, "pid": os.getpid(),
                                          "updated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    st = json.loads((out / "status.json").read_text())
    st.update(state="finished", updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
    write_json(out / "status.json", st)
    log("finished")


def rng_accept(S, isomer_id, chain, it):
    """The Metropolis draw has its own stream, so it does not depend on how many proposal tries were needed."""
    return np.random.default_rng(np.random.SeedSequence([S["seed"] + 1, int(isomer_id[-2:]), chain, it])).random()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FAILED:\n" + traceback.format_exc())
        sys.exit(1)
