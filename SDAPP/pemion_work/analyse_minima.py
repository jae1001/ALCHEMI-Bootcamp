"""Deduplicate the production minima into basins and report search convergence (guideline sections 8 and 9).

Reads production/minima_all.csv and .sdf (never modifies them) and writes production/analysis/:
  basins.csv          one row per unique basin: lowest structure, rediscovery count, families, H-bond pattern, torsions
  assignment.csv      every accepted minimum -> basin, with RMSD/torsion distance to the basin representative
  basins_lowest.sdf   lowest-energy structure of the 20 lowest basins per isomer (V3000, atom maps kept)
  sensitivity.csv     basin counts for other RMSD / torsion tolerances
  convergence.json    the section 9 criteria, per isomer, with the verdict

Identity test (all three must hold; energy is only a prefilter, as the guideline says equal energy is not identity):
  * skeleton RMSD < RMSD_TOL after a proper-rotation (Kabsch, det +1) alignment. The skeleton is every heavy atom
    except sulfonic-acid oxygens, with each six-membered ring represented by its centroid plus its substituted atoms,
    so a 180-degree flip of a symmetric ring or a relabelling of equivalent SO3H oxygens does not count as a change
    (the symmetry-informed mapping the guideline asks for, without a factorial permutation search);
  * every one of the six bridge torsions within TORS_TOL (periodic difference);
  * identical directed acid hydrogen-bond pattern (donor group -> acceptor group, H...O < 2.2 A), so different acid
    proton arrangements are never merged.
Usage: python analyse_minima.py              round 1 only -> production/analysis/
       python analyse_minima.py --round2     rounds 1 + 2 clustered together -> production_round2/analysis/, plus
                                             round-2 statistics: whether hops return to their parent basin or find a
                                             lower one, and whether the fresh Sobol round (sobol2) found basins within
                                             20 kJ/mol that round 1 never reached (the section 9 test)
       python analyse_minima.py --bh         rounds 1 + 2 + basin hopping (bh/iter_*.csv, .sdf.gz) clustered together
                                             -> bh/analysis/. A chain that revisits a basin is not an independent find,
                                             so basins also report independent_finds = distinct non-BH starts + distinct
                                             BH chains, and the >=3-seed test uses it; best_by_iteration.csv gives the
                                             lowest energy so far after each BH iteration.
       add --screened to any mode: re-check every accepted minimum with the current pemion_lib.chemical_state()
                                             (which since 2 Dec 2026 also rejects fused H and stretched C-H / O-H,
                                             the AIMNet2 holes found by basin hopping), drop the ones that fail, list
                                             them in excluded.csv, and write to analysis_screened/ next to analysis/
                                             (analysis/ stays as it was: the DFT single points name files in it).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
import pemion_lib as L  # noqa: E402
PROD = WORK / "production"
OUT = PROD / "analysis"
EV = 96.48533212                       # kJ/mol per eV
RMSD_TOL, TORS_TOL, HB_CUT = 0.35, 15.0, 2.2
E_PREFILTER = 2.0                      # kJ/mol; identical minima at fmax 0.002 eV/A agree far better than this
WINDOW = 20.0                          # kJ/mol reporting window of section 9
TORS = [f"bridge_{b}_phi{k}" for b in (1, 2) for k in (1, 2, 3)]


def skeleton_and_groups(mol):
    """Skeleton point recipe (index lists) and the acid groups: S index -> (O indices, acid H index)."""
    heavy_deg = {a.GetIdx(): sum(n.GetAtomicNum() > 1 for n in a.GetNeighbors()) for a in mol.GetAtoms()}
    rings = [r for r in mol.GetRingInfo().AtomRings() if len(r) == 6]
    in_ring = {i for r in rings for i in r}
    groups = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() == "S":
            os_ = [n.GetIdx() for n in a.GetNeighbors() if n.GetSymbol() == "O"]
            hs = [h.GetIdx() for o in os_ for h in mol.GetAtomWithIdx(o).GetNeighbors() if h.GetSymbol() == "H"]
            groups[a.GetIdx()] = (os_, hs)
    acid_o = {o for os_, _ in groups.values() for o in os_}
    singles = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1 and a.GetIdx() not in acid_o
               and (a.GetIdx() not in in_ring or heavy_deg[a.GetIdx()] >= 3)]
    return singles, [list(r) for r in rings], groups


def skeleton(pos, singles, rings):
    return np.vstack([pos[singles], np.array([pos[r].mean(0) for r in rings])])


def kabsch_rmsd(p, q):
    p, q = p - p.mean(0), q - q.mean(0)
    u, s, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    s[-1] *= d                                            # proper rotations only: mirror images stay distinct
    return float(np.sqrt(max((np.sum(p * p) + np.sum(q * q) - 2 * s.sum()) / len(p), 0.0)))


def hbond_pattern(pos, groups, smap):
    out = set()
    for s_d, (_, hs) in groups.items():
        for h in hs:
            for s_a, (os_, _) in groups.items():
                if s_a != s_d and min(np.linalg.norm(pos[h] - pos[o]) for o in os_) < HB_CUT:
                    out.add((smap[s_d], smap[s_a]))
    return tuple(sorted(out))


def tors_dist(a, b):
    d = np.abs((a - b + 180.0) % 360.0 - 180.0)
    return float(d.max())


def cluster(rows, rmsd_tol, tors_tol):
    """Greedy, in energy order: each minimum joins the first lower basin it matches, else founds a new one."""
    reps, assign = [], []
    for i, r in enumerate(rows):
        hit = None
        for b in reversed(reps):                          # nearest in energy first
            if r["kj"] - rows[b]["kj"] > E_PREFILTER:
                break
            if rows[b]["hb"] != r["hb"]:
                continue
            t = tors_dist(r["tors"], rows[b]["tors"])
            if t > tors_tol:
                continue
            d = kabsch_rmsd(r["skel"], rows[b]["skel"])
            if d < rmsd_tol:
                hit = (b, d, t)
                break
        if hit is None:
            reps.append(i)
            assign.append((i, 0.0, 0.0))
        else:
            assign.append(hit)
    return reps, assign


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--round2", action="store_true")
    ap.add_argument("--bh", action="store_true")
    ap.add_argument("--screened", action="store_true")
    args = ap.parse_args()
    sources = [(1, PROD / "minima_all.csv", PROD / "minima_all.sdf")]
    out_dir = OUT
    if args.round2:
        r2 = WORK / "production_round2"
        sources.append((2, r2 / "minima_round2.csv", r2 / "minima_round2.sdf"))
        out_dir = r2 / "analysis"
    if args.bh:
        r2, bh = WORK / "production_round2", WORK / "bh"
        sources.append((2, r2 / "minima_round2.csv", r2 / "minima_round2.sdf"))
        sources += [(3, f, f.with_suffix("").with_suffix(".sdf.gz")) for f in sorted(bh.glob("iter_*.csv"))]
        out_dir = bh / "analysis"
    if args.screened:
        out_dir = out_dir.with_name("analysis_screened")
    out_dir.mkdir(exist_ok=True)
    parts = []
    for rnd, csv, _ in sources:
        t = pd.read_csv(csv)
        t["round"] = rnd
        parts.append(t)
    table = pd.concat(parts, ignore_index=True)
    acc = table[table.status == "minimised_provisional"].copy()
    # independent seed: a non-BH start is its own seed; all minima of one BH chain share one seed
    chain = acc["chain"] if "chain" in acc else pd.Series(-1, index=acc.index)   # only basin-hopping rows have one
    acc["seed"] = np.where(acc["round"] == 3, "bh_chain_" + chain.fillna(-1).astype(int).astype(str), acc.start_id)
    names = set(acc.start_id)
    sdf = {}
    for _, _, sdf_path in sources:
        supplier = (Chem.ForwardSDMolSupplier(gzip.open(sdf_path), removeHs=False) if sdf_path.suffix == ".gz"
                    else Chem.SDMolSupplier(str(sdf_path), removeHs=False))
        sdf.update({m.GetProp("_Name"): m for m in supplier if m is not None and m.GetProp("_Name") in names})
    assert len(sdf) == len(acc) == len(names), (len(sdf), len(acc), len(names))
    excluded = []
    if args.screened:
        for r in acc.itertuples():
            m = sdf[r.start_id]
            state = L.chemical_state(m, m.GetConformer().GetPositions())
            if state != "intact":
                excluded.append({"start_id": r.start_id, "word": r.word, "round": r.round, "energy_eV": r.energy_eV,
                                 "state_now": state})
        acc = acc[~acc.start_id.isin({e["start_id"] for e in excluded})].copy()
        pd.DataFrame(excluded, columns=["start_id", "word", "round", "energy_eV", "state_now"]).to_csv(
            out_dir / "excluded.csv", index=False)
        print(f"screened: {len(excluded)} accepted minima fail the current chemical_state() and are excluded")

    basin_rows, assign_rows, sens_rows, conv, lowest, best_rows = [], [], [], {}, [], []
    for word, g in acc.groupby("word"):
        g = g.sort_values("energy_eV").reset_index(drop=True)
        template = sdf[g.start_id[0]]
        singles, rings, groups = skeleton_and_groups(template)
        smap = {i: template.GetAtomWithIdx(i).GetAtomMapNum() for i in groups}
        e0 = g.energy_eV.min()
        rows = []
        for r in g.itertuples():
            m = sdf[r.start_id]
            pos = m.GetConformer().GetPositions()
            rows.append({"kj": (r.energy_eV - e0) * EV, "skel": skeleton(pos, singles, rings),
                         "tors": np.array([getattr(r, c) for c in TORS]), "hb": hbond_pattern(pos, groups, smap)})

        for rt, tt in [(0.25, 10.0), (0.35, 15.0), (0.5, 15.0), (0.35, 25.0), (0.5, 25.0)]:
            reps_s, _ = cluster(rows, rt, tt)
            kj = np.array([rows[b]["kj"] for b in reps_s])
            sens_rows.append({"word": word, "rmsd_tol_A": rt, "torsion_tol_deg": tt, "basins": len(reps_s),
                              f"basins_within_{WINDOW:.0f}kJ": int((kj < WINDOW).sum())})

        reps, assign = cluster(rows, RMSD_TOL, TORS_TOL)
        bid = {b: f"{word}_B{k:04d}" for k, b in enumerate(reps)}
        members = {b: [] for b in reps}
        for i, (b, d, t) in enumerate(assign):
            members[b].append(i)
            assign_rows.append({"start_id": g.start_id[i], "word": word, "round": int(g["round"][i]),
                                "family": g.family[i], "basin_id": bid[b],
                                "rel_kJ_mol": rows[i]["kj"], "rmsd_to_rep_A": d, "torsion_to_rep_deg": t})
        for k, b in enumerate(reps):
            mem = g.iloc[members[b]]
            basin_rows.append({
                "basin_id": bid[b], "word": word, "isomer_id": g.isomer_id[b], "rank": k,
                "rel_kJ_mol": rows[b]["kj"], "energy_eV": g.energy_eV[b], "fmax_eV_A": g.fmax_eV_A[b],
                "representative": g.start_id[b], "times_found": len(mem),
                "families": "+".join(sorted(mem.family.unique())), "n_families": mem.family.nunique(),
                "rounds": "+".join(str(x) for x in sorted(mem["round"].unique())),
                "found_in_round_1": bool((mem["round"] == 1).any()),
                "backgrounds": "+".join(str(int(x)) for x in sorted(mem.background.dropna().unique())),
                "independent_finds": mem.seed.nunique(),
                "bh_chains": int(mem[mem["round"] == 3].seed.nunique()),
                "n_acid_hbonds": len(rows[b]["hb"]),
                "hbond_pattern": ";".join(f"{a}>{c}" for a, c in rows[b]["hb"]),
                **{c: g[c][b] for c in TORS}})
            if k < 20:
                m = Chem.Mol(sdf[g.start_id[b]])
                m.SetProp("_Name", bid[b])
                for key, val in (("basin_id", bid[b]), ("rel_kJ_mol", f"{rows[b]['kj']:.3f}"),
                                 ("times_found", str(len(mem))), ("representative", g.start_id[b])):
                    m.SetProp(key, val)
                lowest.append(m)

        # Section 9 criteria that one round can already speak to.
        b = pd.DataFrame([r for r in basin_rows if r["word"] == word])
        lead = b[b.rel_kJ_mol < WINDOW]
        n = len(g)
        singles_low = int((lead.times_found == 1).sum())
        conv[word] = {
            "accepted_minima": n, "basins": len(b), f"basins_within_{WINDOW:.0f}kJ": len(lead),
            "lowest_energy_eV": float(e0), "lowest_basin_times_found": int(b.times_found.iloc[0]),
            "lowest_basin_families": b.families.iloc[0],
            "lowest_basin_independent_finds": int(b.independent_finds.iloc[0]),
            "lowest_basin_acid_hbonds": int(b.n_acid_hbonds.iloc[0]),
            "leading_basins_found_>=3_seeds_and_>=2_families": int(((lead.independent_finds >= 3) & (lead.n_families >= 2)).sum()),
            # Good-Turing: chance that one more start lands in a so-far-unseen basin within the window
            "p_new_low_basin_per_start": singles_low / n,
            "distinct_hbond_patterns_in_window": int(lead.hbond_pattern.nunique()),
            "spectator_bridge_2_spread_deg_in_window": float(np.ptp(lead[TORS[3:]].to_numpy(), axis=0).max()) if len(lead) > 1 else 0.0,
            "fresh_rounds_without_new_low_basin": 0,
            "verdict": "search_incomplete",
        }
        if args.bh:
            prev = b[b.rounds.str.contains("1|2")]
            prev_low = float(prev.rel_kJ_mol.min())
            new_low = lead[~lead.rounds.str.contains("1|2")]
            gb = g[g["round"] == 3]
            best = gb.groupby("iteration").energy_eV.min().cummin()
            e12 = float(g[g["round"] < 3].energy_eV.min())
            best_rows.extend({"word": word, "iteration": int(i), "best_rel_rounds12_kJ_mol": (e - e12) * EV}
                             for i, e in best.items())
            conv[word].update({
                "bh_minima_converged_intact": len(gb),
                "lowest_improvement_over_rounds12_kJ": round(prev_low, 3),
                "new_basins_within_window_not_in_rounds12": len(new_low),
                "last_iteration_with_new_lowest": int(best.diff().fillna(-1).lt(-1e-6).iloc[::-1].idxmax()),
                "acid_hbonds_rounds12_lowest": int(prev.n_acid_hbonds.iloc[0]),
                "spearman_energy_vs_acid_hbonds_in_lowest_200": float(
                    b.head(200)[["rel_kJ_mol", "n_acid_hbonds"]].corr(method="spearman").iloc[0, 1]),
            })
        if args.round2:
            a = pd.DataFrame([r for r in assign_rows if r["word"] == word])
            bb = b.set_index("basin_id")
            hops = a[a.family == "hop"].merge(table[["start_id", "parent_basin"]], on="start_id")
            # Parent basins are named in round-1 numbering; map each to its combined basin via its representative.
            r1b = pd.read_csv(OUT / "basins.csv").set_index("basin_id").representative
            rep_to_basin = a.set_index("start_id").basin_id
            hops["parent_now"] = hops.parent_basin.map(r1b).map(rep_to_basin)
            hops["parent_kj"] = hops.parent_now.map(bb.rel_kJ_mol)
            fresh = a[(a.family == "sobol2")]
            new_low = lead[~lead.found_in_round_1]
            r1_low = float(b[b.found_in_round_1].rel_kJ_mol.min())
            conv[word].update({
                "round2_hops_accepted": len(hops),
                "hops_back_in_parent_basin": int((hops.basin_id == hops.parent_now).sum()),
                "hops_lower_than_parent": int((hops.rel_kJ_mol < hops.parent_kj - 0.1).sum()),
                "sobol2_accepted": len(fresh),
                "lowest_improvement_over_round1_kJ": round(r1_low, 3),
                "new_basins_within_window_not_in_round1": len(new_low),
                "new_basins_within_window_from_sobol2_only": int(new_low.families.eq("sobol2").sum()),
                "new_basins_within_window_from_hops": int(new_low.families.str.contains("hop").sum()),
                "fresh_rounds_without_new_low_basin": int(not new_low.families.str.contains("sobol2").any()),
            })

    pd.DataFrame(basin_rows).to_csv(out_dir / "basins.csv", index=False)
    pd.DataFrame(assign_rows).to_csv(out_dir / "assignment.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(out_dir / "sensitivity.csv", index=False)
    if best_rows:
        pd.DataFrame(best_rows).to_csv(out_dir / "best_by_iteration.csv", index=False)
    w = Chem.SDWriter(str(out_dir / "basins_lowest.sdf"))
    w.SetForceV3000(True)
    for m in lowest:
        w.write(m)
    w.close()
    conv["_settings"] = {"rmsd_tol_A": RMSD_TOL, "torsion_tol_deg": TORS_TOL, "hbond_cut_A": HB_CUT,
                         "energy_prefilter_kJ": E_PREFILTER, "window_kJ": WINDOW,
                         "label": "sPPB_type_research_trimer; AIMNet2+Coulomb+D3, provisional (no quantum reference)"}
    conv["_settings"]["rounds"] = sorted({s[0] for s in sources})
    conv["_settings"]["screened"] = bool(args.screened)
    if args.screened:
        conv["_settings"]["excluded_minima"] = {w: sum(e["word"] == w for e in excluded) for w in sorted(acc.word.unique())}
    (out_dir / "convergence.json").write_text(json.dumps(conv, indent=2))
    print(json.dumps(conv, indent=2))
    print(pd.DataFrame(sens_rows).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
