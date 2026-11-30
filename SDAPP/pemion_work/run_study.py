#!/usr/bin/env python3
"""Unattended joint-torsion search for the three pilot isomers (option 2 of the pilot report).

Per isomer, the guideline's starting budget of 816 proposals:
  * 432 joint torsion-grid starts: bridge_1 (phi1, phi2, phi3) on {-150,-90,-30,30,90,150} deg, on 2 spectator backgrounds
  * 256 scrambled-Sobol triplets on the torsion torus, 64 on each of 4 spectator backgrounds
  * 128 fresh ETKDGv3 embeddings (seeds distinct from the pilot), embedded on CPU while the GPU works
Backgrounds are independent ETKDGv3 embeddings relaxed to 0.02 eV/A. Grid and Sobol starts are made by rigid fragment
rotations about the three bridge bonds and are first relaxed with a periodic torsion restraint
(kappa = 0.5 eV, FIRE2 to 0.05 eV/A, cap 1000 steps); then every start is relaxed without any restraint: FIRE2 to
0.02 eV/A (cap 2000), then L-BFGS to 0.002 eV/A (cap 10000), in batches that are refilled as molecules finish.
Acceptance comes from a fresh model call (physical energy only) and the chemical-state check.

Work is split into chunks of up to 256 starts; each finished chunk is written to production/chunks/ and a restart
skips it. Run:  python run_study.py            (or --test for a tiny end-to-end check into production_test/)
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
GRID = [-150.0, -90.0, -30.0, 30.0, 90.0, 150.0]
SETTINGS = {
    "grid_backgrounds": 2, "sobol_points": 256, "sobol_backgrounds": 4, "etkdg_starts": 128,
    "etkdg_seed_base": 31_000_000, "background_seed_base": 32_000_000, "sobol_seed_base": 33_000_000,
    "kappa_eV": 0.5, "restrained_fmax": 0.05, "restrained_steps": 1000,
    "fire_fmax": 0.02, "fire_steps": 2000, "final_fmax": 0.002, "final_steps": 10000,
    "chunk_size": 256, "batch_size": 64, "refill_every": 10,
}


def log(msg):
    print(f"[{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="tiny end-to-end run into production_test/")
    args = ap.parse_args()
    S = dict(SETTINGS)
    out = WORK / ("production_test" if args.test else "production")
    grid = GRID
    if args.test:
        S.update(grid_backgrounds=1, sobol_points=4, sobol_backgrounds=2, etkdg_starts=2, restrained_steps=40,
                 fire_steps=60, final_steps=60, chunk_size=6, batch_size=4)
        grid = [-90.0, 90.0]
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    n_workers = max(1, (os.cpu_count() or 2) - 2)

    # The CPU pool is created and fed before CUDA is touched, so its forked workers never inherit a CUDA context.
    import pemion_lib as L
    pool = ProcessPoolExecutor(max_workers=n_workers, mp_context=get_context("fork"))
    bg_jobs = [(w, S["background_seed_base"] + 1000 * int(iso[-2:]) + k)
               for w, iso in ISOMERS.items() for k in range(max(S["grid_backgrounds"], S["sobol_backgrounds"]))]
    et_jobs = [(w, S["etkdg_seed_base"] + 1000 * int(iso[-2:]) + k) for w, iso in ISOMERS.items()
               for k in range(S["etkdg_starts"])]
    bg_futures = [pool.submit(L.embed, j) for j in bg_jobs]
    et_cache = out / "etkdg_embeddings.npz"
    et_futures = None if et_cache.exists() else [pool.submit(L.embed, j) for j in et_jobs]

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
    log(f"start: {'TEST ' if args.test else ''}search of {list(ISOMERS)}; settings {json.dumps(S)}; "
        f"{n_workers} embedding workers; output {out}")

    def write_status(**kw):
        st = json.loads(status_path.read_text()) if status_path.exists() else {}
        st.update(kw, updated_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), pid=os.getpid())
        status_path.write_text(json.dumps(st, indent=2) + "\n")

    # ------------------------------------------------------------------------------------------- engines
    def run_restrained(datas, words, targets_rad):
        """FIRE2 with the torsion restraint in plain batches (no refill); returns positions and bias energies."""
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
        """FIRE2 then L-BFGS, refilled batches; returns {local id: (positions, fire steps, lbfgs steps)}."""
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

    def finish(records, positions):
        """Fresh physical energies and forces, chemical state, torsions; returns rows and molecules for the SDF."""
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
            m = Chem.Mol(mols[r["word"]])
            conf = Chem.Conformer(m.GetNumAtoms())
            for i, xyz in enumerate(p):
                conf.SetAtomPosition(i, xyz.tolist())
            m.RemoveAllConformers()
            m.AddConformer(conf, assignId=True)
            m.SetProp("_Name", r["start_id"])
            for key in ("isomer_id", "word", "family", "energy_eV", "fmax_eV_A", "exit_reason", "chemical_state", "status"):
                m.SetProp(key, str(row[key]))
            m.SetProp("MODEL", L.MODEL_ID + "; AIMNet2+Coulomb+D3, provisional (no quantum reference)")
            out_mols.append(m)
        return rows, out_mols

    # ------------------------------------------------------------------------------------------- backgrounds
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
        recs = [{"word": w, "isomer_id": ISOMERS[w], "start_id": f"{w}_background_{s}", "family": "background",
                 "rng_seed": s} for w, s, *_ in emb]
        datas = [L.to_atomic_data(mols[w], p, device, simulation_id=k) for k, (w, s, cid, p, _) in enumerate(emb)]
        saved = dict(S)
        S.update(final_fmax=S["fire_fmax"], final_steps=S["fire_steps"])         # backgrounds: 0.02 eV/A only
        res = run_unrestrained(datas)
        S.update(final_fmax=saved["final_fmax"], final_steps=saved["final_steps"])
        writer = Chem.SDWriter(str(bg_file))
        writer.SetForceV3000(True)
        for k, r in enumerate(recs):
            p = res[k][0]
            if p is None:
                raise RuntimeError(f"background {r['start_id']} did not come back from the run")
            backgrounds[r["word"]].append(p)
            m = Chem.Mol(mols[r["word"]])
            conf = Chem.Conformer(m.GetNumAtoms())
            for i, xyz in enumerate(p):
                conf.SetAtomPosition(i, xyz.tolist())
            m.RemoveAllConformers()
            m.AddConformer(conf, assignId=True)
            m.SetProp("_Name", r["start_id"])
            m.SetProp("word", r["word"])
            m.SetProp("rng_seed", str(r["rng_seed"]))
            writer.write(m)
        writer.close()
        log(f"backgrounds: {len(recs)} embedded and relaxed to {S['fire_fmax']} eV/A -> {bg_file.name}")

    # ------------------------------------------------------------------------------------------- the start list
    starts = []
    for w, iso in ISOMERS.items():
        for bgi in range(S["grid_backgrounds"]):
            for a in grid:
                for b_ in grid:
                    for c in grid:
                        starts.append({"word": w, "isomer_id": iso, "family": "grid", "background": bgi,
                                       "target_deg": (a, b_, c)})
        sob = qmc.Sobol(d=3, scramble=True, seed=S["sobol_seed_base"] + int(iso[-2:]))
        pts = -180.0 + 360.0 * (sob.random_base2(int(np.log2(S["sobol_points"]))) if S["sobol_points"] & (S["sobol_points"] - 1) == 0
                                else sob.random(S["sobol_points"]))
        for k, t in enumerate(pts):
            starts.append({"word": w, "isomer_id": iso, "family": "sobol", "background": k % S["sobol_backgrounds"],
                           "target_deg": tuple(float(x) for x in t), "sobol_seed": S["sobol_seed_base"] + int(iso[-2:])})
    for w, s in et_jobs:
        starts.append({"word": w, "isomer_id": ISOMERS[w], "family": "etkdg", "rng_seed": s})
    for k, st in enumerate(starts):
        st["start_id"] = (f"{st['word']}_{st['family']}_" +
                          (f"{st['rng_seed']}" if st["family"] == "etkdg" else f"bg{st['background']}_{k:05d}"))
    chunks = [starts[i:i + S["chunk_size"]] for i in range(0, len(starts), S["chunk_size"])]
    write_status(state="running", n_starts=len(starts), n_chunks=len(chunks), settings=S)
    log(f"starts: {len(starts)} in {len(chunks)} chunks of up to {S['chunk_size']} "
        f"({sum(s['family'] == 'grid' for s in starts)} grid, {sum(s['family'] == 'sobol' for s in starts)} Sobol, "
        f"{sum(s['family'] == 'etkdg' for s in starts)} ETKDG)")

    etkdg_pos = None
    t_chunks = []
    for ci, chunk in enumerate(chunks):
        csv_path = out / "chunks" / f"chunk_{ci:03d}.csv"
        if csv_path.exists():
            log(f"chunk {ci}: already done, skipped")
            continue
        t0 = time.time()
        records, positions = [], []
        # 1. Starting geometries
        for st in chunk:
            r = {k: v for k, v in st.items() if k != "target_deg"}
            if st["family"] == "etkdg":
                if etkdg_pos is None:
                    if et_futures is not None:
                        log("waiting for the ETKDG embeddings to finish ...")
                        emb = [f.result() for f in et_futures]
                        np.savez(et_cache, **{f"{w}_{s}": (p if p is not None else np.zeros((0, 3))) for w, s, cid, p, _ in emb})
                        log(f"ETKDG embeddings: {sum(p is not None for *_, p, _ in emb)}/{len(emb)} succeeded")
                    etkdg_pos = dict(np.load(et_cache))
                p = etkdg_pos[f"{st['word']}_{st['rng_seed']}"]
                r["start_state"] = "embedding_failed" if len(p) == 0 else "ok"
                positions.append(None if len(p) == 0 else p)
            else:
                tgt = np.radians(st["target_deg"])
                p = L.set_chart(backgrounds[st["word"]][st["background"]], mols[st["word"]], charts[st["word"]]["bridge_1"], tgt)
                act = L.torsions_deg(p, charts[st["word"]]["bridge_1"])
                r.update({f"target_phi{i + 1}": round(t, 2) for i, t in enumerate(st["target_deg"])})
                r.update({f"start_phi{i + 1}": round(float(a), 2) for i, a in enumerate(act)})
                bad = L.impossible(mols[st["word"]], p)
                r["start_state"] = "rejected_impossible" if bad else "ok"
                positions.append(None if bad else p)
            records.append(r)
        # 2. Restrained pre-relaxation of the torsion starts
        idx_r = [k for k, r in enumerate(records) if r["family"] != "etkdg" and positions[k] is not None]
        if idx_r:
            datas = [L.to_atomic_data(mols[records[k]["word"]], positions[k], device) for k in idx_r]
            tg = [np.radians([records[k][f"target_phi{i + 1}"] for i in range(3)]) for k in idx_r]
            p_r, bias = run_restrained(datas, [records[k]["word"] for k in idx_r], tg)
            e_r = {}
            for s in range(0, len(idx_r), S["batch_size"]):
                ids = idx_r[s:s + S["batch_size"]]
                b = Batch.from_data_list([L.to_atomic_data(mols[records[k]["word"]], p_r[idx_r.index(k)], device) for k in ids])
                e, _ = L.evaluate_batch(model, b)
                e_r.update({k: float(e[j]) for j, k in enumerate(ids)})
            for j, k in enumerate(idx_r):
                act = L.torsions_deg(p_r[j], charts[records[k]["word"]]["bridge_1"])
                records[k].update({f"restrained_phi{i + 1}": round(float(a), 2) for i, a in enumerate(act)})
                records[k]["restrained_bias_eV"] = float(bias[j])
                records[k]["restrained_physical_energy_eV"] = e_r[k]
                positions[k] = p_r[j]
        # 3. Unrestrained relaxation of every start, refilled batches
        idx_u = [k for k in range(len(records)) if positions[k] is not None]
        datas = [L.to_atomic_data(mols[records[k]["word"]], positions[k], device, simulation_id=j) for j, k in enumerate(idx_u)]
        res = run_unrestrained(datas) if datas else {}
        final = [None] * len(records)
        for j, k in enumerate(idx_u):
            p, n1, n2 = res[j]
            final[k] = p
            records[k].update(fire_steps=n1, lbfgs_steps=n2)
        # 4. Acceptance and the chunk's files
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
        csv_path.with_suffix(".tmp").rename(csv_path)              # the CSV marks the chunk as done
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

    # ------------------------------------------------------------------------------------------- gather
    allrows = pd.concat([pd.read_csv(out / "chunks" / f"chunk_{j:03d}.csv") for j in range(len(chunks))], ignore_index=True)
    best = allrows[allrows.status == "minimised_provisional"].groupby("isomer_id")["energy_eV"].min()
    allrows["rel_kJ_mol"] = (allrows["energy_eV"] - allrows["isomer_id"].map(best)) * L.EV_TO_KJ
    allrows.to_csv(out / "minima_all.csv", index=False)
    writer = Chem.SDWriter(str(out / "minima_all.sdf"))
    writer.SetForceV3000(True)
    for j in range(len(chunks)):
        for m in Chem.SDMolSupplier(str(out / "chunks" / f"chunk_{j:03d}.sdf"), removeHs=False):
            writer.write(m)
    writer.close()
    summary = allrows.groupby(["word", "family", "status"]).size().unstack(fill_value=0)
    log("finished; per isomer, family and status:\n" + summary.to_string())
    write_status(state="finished", hours=round((time.time() - t_start) / 3600, 2),
                 accepted=int((allrows.status == "minimised_provisional").sum()))
    pool.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log("FAILED:\n" + traceback.format_exc())
        sys.exit(1)
