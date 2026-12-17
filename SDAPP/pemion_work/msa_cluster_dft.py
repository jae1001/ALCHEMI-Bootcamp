"""H-bond motif test, step 2 (QM environment ~/qm-venv, GPU): wB97M-D3(BJ)/def2-TZVP single points of the
methanesulfonic acid clusters of msa_cluster_geoms.py (AIMNet2 geometries), with the same many-body split:

  binding      = E(cluster) - N E(relaxed monomer)
  interaction  = E(cluster) - sum_i E(i)               (fragments frozen at their cluster geometry)
  two_body     = sum_{i<j} [E(ij) - E(i) - E(j)]
  many_body    = interaction - two_body

Same functional, basis, grids and SCF route as the trimer single points (qm_single_point.py: gpu4pyscf RKS,
xc "wb97m-d3bj", direct J/K, grids level 3), conv_tol 1e-9. No counterpoise: the TZVP dimer BSSE was 2-5 kJ/mol
(msa_dft.py), similar for AIMNet2-vs-DFT in every motif, and the trimer comparison has none either.
Each SCF is cached in msa_diag/cluster_dft_cache.json (restart skips finished ones). Writes
msa_diag/clusters_comparison.json. --acid bsa: benzenesulfonic acid clusters (bsa_clusters*.json, bsa_cluster_dft_cache.json).
--basis def2-qzvp: basis-set check of the H-bond energies (17 Dec 2026), files tagged with the basis
(cluster_dft_cache_def2-qzvp.json, clusters_comparison_def2-qzvp.json); same geometries, so every term compares directly.
--df: density-fitted J/K (def2-universal-jkfit); 0.02 kJ/mol from direct J/K on a TZVP pair interaction, and far faster
(direct J/K did not finish one QZVP monomer in 10 min, 17 Dec 2026).
  CUDA_VISIBLE_DEVICES=0 python msa_cluster_dft.py [--acid bsa] [--basis def2-qzvp --df]
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pyscf
from gpu4pyscf import dft
from rdkit import Chem

WORK = Path(__file__).resolve().parent
OUT = WORK / "msa_diag"
H = 2625.499639
_ap = argparse.ArgumentParser()
_ap.add_argument("--acid", choices=["msa", "bsa"], default="msa")
_ap.add_argument("--basis", default="def2-tzvp")
_ap.add_argument("--df", action="store_true")
_args = _ap.parse_args()
ACID, BASIS = _args.acid, _args.basis
TAG = "" if BASIS == "def2-tzvp" else f"_{BASIS}"
PRE = "" if ACID == "msa" else "bsa_"
cache_path = OUT / f"{PRE}cluster_dft_cache{TAG}.json"
cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}


def scf(key, sym, pos):
    if key in cache:
        return cache[key]["e"]
    mol = pyscf.M(atom=list(zip(sym, map(tuple, pos))), basis=BASIS, charge=0, spin=0, verbose=0, max_memory=40000)
    mf = dft.RKS(mol, xc="wb97m-d3bj")
    if _args.df:
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = 3
    mf.conv_tol = 1e-9
    mf.max_cycle = 100
    t = time.time()
    e = float(mf.kernel())
    assert mf.converged, key
    cache[key] = {"e": e, "nao": mol.nao, "natm": mol.natm, "seconds": round(time.time() - t, 1),
                  "engine": "gpu4pyscf" + (" DF-JK" if _args.df else "")}
    cache_path.write_text(json.dumps(cache, indent=1))
    print(f"  {key}: {e:.10f} Eh, {mol.nao} AO, {cache[key]['seconds']} s", flush=True)
    return e


def main():
    ms = {m.GetProp("_Name"): m for m in Chem.SDMolSupplier(str(OUT / f"{PRE}clusters.sdf"), removeHs=False, sanitize=False)}
    ai = json.loads((OUT / f"{PRE}clusters_aimnet.json").read_text())
    mono = ms[f"{ACID}_monomer"]
    n1 = mono.GetNumAtoms()
    sym1 = [a.GetSymbol() for a in mono.GetAtoms()]
    e_mono = scf(f"{ACID}_monomer", sym1, mono.GetConformer().GetPositions())
    out = {"label": f"{ACID}: " + "methanesulfonic (msa) / benzenesulfonic (bsa) acid clusters, H-bond motif test: wB97M-D3(BJ)/" + BASIS + " at AIMNet2+Coulomb+D3 "
                    "geometries vs AIMNet2, gas phase; energies in kJ/mol; error = AIMNet2 - DFT", "clusters": []}
    for c in sorted(ai["clusters"], key=lambda c: (c["n"], c["energy_eV"])):  # trimers first
        name, n = c["name"], c["n"]
        p = ms[name].GetConformer().GetPositions()
        frag = [p[i * n1:(i + 1) * n1] for i in range(n)]
        e = scf(name, sym1 * n, p)
        e1 = [scf(f"{name}|{i}", sym1, frag[i]) for i in range(n)]
        pairs = list(itertools.combinations(range(n), 2))
        e2 = [scf(f"{name}|{i}{j}", sym1 * 2, np.vstack([frag[i], frag[j]])) for i, j in pairs]
        inter = (e - sum(e1)) * H
        two = sum((e2[k] - e1[i] - e1[j]) * H for k, (i, j) in enumerate(pairs))
        row = {k: c[k] for k in ("name", "n", "motif", "hbonds", "doubles", "rings", "open")}
        row.update({"DFT_binding": (e - n * e_mono) * H, "DFT_interaction": inter, "DFT_two_body": two,
                    "DFT_many_body": inter - two,
                    "AIMNet2_binding": c["binding_kJ"], "AIMNet2_interaction": c["interaction_kJ"],
                    "AIMNet2_two_body": c["two_body_kJ"], "AIMNet2_many_body": c["many_body_kJ"]})
        for k in ("binding", "interaction", "two_body", "many_body"):
            row[f"error_{k}"] = row[f"AIMNet2_{k}"] - row[f"DFT_{k}"]
        row["error_binding_per_hbond"] = row["error_binding"] / max(c["hbonds"], 1)
        out["clusters"].append(row)
        (OUT / f"{PRE}clusters_comparison{TAG}.json").write_text(json.dumps(out, indent=2))
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)


if __name__ == "__main__":
    main()
