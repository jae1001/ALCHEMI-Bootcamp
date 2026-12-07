"""TZVP re-ranking of the five lowest screened basins per isomer (bh/analysis_screened), run on ruby by
run_qm_rerank.sh. Per isomer: energies relative to screened B0000 at wB97M-D3(BJ)/def2-TZVP and at AIMNet2+Coulomb+D3,
the dispersion part, O-H...O H-bond count and radius of gyration of each geometry, and the Spearman rank correlation.
Screened B0000 reuses the Brev single point of the identical structure (coordinates checked equal on 3 Dec 2026).
Writes qm/rerank_comparison.json. Run from pemion_work in the QM environment (needs rdkit, numpy, scipy)."""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from scipy.stats import spearmanr

q = Path("qm")
H, EV = 2625.499639, 96.48533212          # kJ/mol per hartree, per eV
SDF = "bh/analysis_screened/basins_lowest.sdf"
B0000 = {"pmpmpm": "pmpmpm_bh_B0000", "pppppp": "pppppp_bh_B0004", "mmmmmm": "mmmmmm_bh_B0000"}
LABEL = ("sPPB_type_research_trimer; energies relative to the screened lowest basin (B0000) per isomer, kJ/mol; "
         "wB97M-D3(BJ)/def2-TZVP single points (gas phase) at the AIMNet2+Coulomb+D3 minimum geometries")


def geometry(m):
    P = m.GetConformer().GetPositions()
    Z = np.array([a.GetAtomicNum() for a in m.GetAtoms()])
    b = np.array([[x.GetBeginAtomIdx(), x.GetEndAtomIdx()] for x in m.GetBonds()])
    bonded = np.zeros((len(Z), len(Z)), bool)
    bonded[b[:, 0], b[:, 1]] = bonded[b[:, 1], b[:, 0]] = True
    d = np.linalg.norm(P[:, None] - P[None], axis=-1)
    hydroxyl_h = [j if Z[i] == 8 else i for i, j in b if {Z[i], Z[j]} == {1, 8}]
    n_hb = sum(1 for h in hydroxyl_h for o in np.where(Z == 8)[0] if not bonded[h, o] and d[h, o] < 2.2)
    return {"n_OH_O_hbonds_lt_2p2A": int(n_hb),
            "radius_of_gyration_A": round(float(np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean())), 2)}


mols = {m.GetProp("_Name"): m for m in Chem.SDMolSupplier(SDF, removeHs=False, sanitize=False) if m}
out = {"label": LABEL, "isomers": {}}
for word, ref_tag in B0000.items():
    recs = []
    for n in range(5):
        tag = ref_tag if n == 0 else f"{word}_bhs_B000{n}"
        f = q / f"{tag}_def2-tzvp.json"
        if f.exists():
            recs.append((n, tag, json.loads(f.read_text())))
    ref = recs[0][2]
    rows = []
    for n, tag, r in recs:
        dt = (r["e_tot_hartree"] - ref["e_tot_hartree"]) * H
        da = (r["aimnet_energy_eV"] - ref["aimnet_energy_eV"]) * EV
        rows.append({"basin": f"{word}_B000{n}", "qm_tag": tag,
                     "dE_tzvp_kJ_mol": round(dt, 1), "dE_aimnet_kJ_mol": round(da, 1),
                     "aimnet_minus_tzvp_kJ_mol": round(da - dt, 1),
                     "dE_dispersion_kJ_mol": round((r["dispersion_hartree"] - ref["dispersion_hartree"]) * H, 1),
                     "converged": r["converged"], "overlap_eigenvectors_removed": r.get("overlap_eigenvectors_removed"),
                     **geometry(mols[f"{word}_B000{n}"])})
    rho = spearmanr([r["dE_aimnet_kJ_mol"] for r in rows], [r["dE_tzvp_kJ_mol"] for r in rows])[0]
    lowest = min(rows, key=lambda r: r["dE_tzvp_kJ_mol"])
    out["isomers"][word] = {"basins": rows, "spearman_aimnet_vs_tzvp": round(float(rho), 2),
                            "tzvp_lowest_of_these": lowest["basin"]}
    print(f"\n{word}  (Spearman {rho:+.2f}; TZVP lowest of these: {lowest['basin']})")
    print("  basin   TZVP  AIMNet2  AIM-TZ   disp  Hbonds   Rg")
    for r in rows:
        print(f"  B000{r['basin'][-1]} {r['dE_tzvp_kJ_mol']:7.1f} {r['dE_aimnet_kJ_mol']:7.1f} {r['aimnet_minus_tzvp_kJ_mol']:7.1f}"
              f" {r['dE_dispersion_kJ_mol']:6.1f} {r['n_OH_O_hbonds_lt_2p2A']:6d} {r['radius_of_gyration_A']:6.2f}"
              f"{'' if r['converged'] else '  NOT CONVERGED'}")
(q / "rerank_comparison.json").write_text(json.dumps(out, indent=2))
