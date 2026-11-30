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
Usage: python analyse_minima.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

WORK = Path(__file__).resolve().parent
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
    OUT.mkdir(exist_ok=True)
    table = pd.read_csv(PROD / "minima_all.csv")
    acc = table[table.status == "minimised_provisional"].copy()
    names = set(acc.start_id)
    sdf = {m.GetProp("_Name"): m for m in Chem.SDMolSupplier(str(PROD / "minima_all.sdf"), removeHs=False)
           if m is not None and m.GetProp("_Name") in names}
    assert len(sdf) == len(acc), (len(sdf), len(acc))

    basin_rows, assign_rows, sens_rows, conv, lowest = [], [], [], {}, []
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
            assign_rows.append({"start_id": g.start_id[i], "word": word, "basin_id": bid[b],
                                "rel_kJ_mol": rows[i]["kj"], "rmsd_to_rep_A": d, "torsion_to_rep_deg": t})
        for k, b in enumerate(reps):
            mem = g.iloc[members[b]]
            basin_rows.append({
                "basin_id": bid[b], "word": word, "isomer_id": g.isomer_id[b], "rank": k,
                "rel_kJ_mol": rows[b]["kj"], "energy_eV": g.energy_eV[b], "fmax_eV_A": g.fmax_eV_A[b],
                "representative": g.start_id[b], "times_found": len(mem),
                "families": "+".join(sorted(mem.family.unique())), "n_families": mem.family.nunique(),
                "backgrounds": "+".join(str(int(x)) for x in sorted(mem.background.dropna().unique())),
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
            "leading_basins_found_>=3_seeds_and_>=2_families": int(((lead.times_found >= 3) & (lead.n_families >= 2)).sum()),
            # Good-Turing: chance that one more start lands in a so-far-unseen basin within the window
            "p_new_low_basin_per_start": singles_low / n,
            "distinct_hbond_patterns_in_window": int(lead.hbond_pattern.nunique()),
            "spectator_bridge_2_spread_deg_in_window": float(np.ptp(lead[TORS[3:]].to_numpy(), axis=0).max()) if len(lead) > 1 else 0.0,
            "fresh_rounds_without_new_low_basin": 0,
            "verdict": "search_incomplete",
        }

    pd.DataFrame(basin_rows).to_csv(OUT / "basins.csv", index=False)
    pd.DataFrame(assign_rows).to_csv(OUT / "assignment.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(OUT / "sensitivity.csv", index=False)
    w = Chem.SDWriter(str(OUT / "basins_lowest.sdf"))
    w.SetForceV3000(True)
    for m in lowest:
        w.write(m)
    w.close()
    conv["_settings"] = {"rmsd_tol_A": RMSD_TOL, "torsion_tol_deg": TORS_TOL, "hbond_cut_A": HB_CUT,
                         "energy_prefilter_kJ": E_PREFILTER, "window_kJ": WINDOW,
                         "label": "sPPB_type_research_trimer; AIMNet2+Coulomb+D3, provisional (no quantum reference)"}
    (OUT / "convergence.json").write_text(json.dumps(conv, indent=2))
    print(json.dumps(conv, indent=2))
    print(pd.DataFrame(sens_rows).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
