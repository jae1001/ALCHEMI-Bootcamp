"""Methanesulfonic acid diagnostic, step 2 (QM environment .qm-venv): wB97M-D3(BJ) single points at the AIMNet2
geometries of msa_geoms.py, in def2-TZVP (the trimer pair), def2-TZVPP (AIMNet2's training basis) and def2-QZVPP
(near the basis-set limit), with counterpoise (CP) corrections.

The electronic part is wB97M-V with its VV10 term off (wB97M-D3(BJ) is that functional plus D3(BJ); checked on the
water dimer: the difference is exactly the D3 energy), so ghost-atom CP calculations never see a dispersion term
on ghost atoms; D3(BJ) is added from the real atoms' geometry. Direct SCF, grids level 3, conv_tol 1e-9, on the CPU:
for 22-44 atoms CPU PySCF was ~7x faster than gpu4pyscf here (28 s vs 190 s for the monomer in def2-TZVP) and
agreed to 1e-10 Eh; the first six cache entries came from the GPU.

  binding     = E(AB) - 2 E(relaxed monomer)            (what AIMNet2's 'binding' compares with)
  binding_CP  = [E(AB) - E(A in AB basis) - E(B in AB basis)] + deformation of A and B (own basis) + D3 binding
Each SCF is cached in msa_diag/dft_cache.json so a restart skips finished ones. Writes msa_diag/comparison.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from pyscf import dft as cdft
from pyscf import gto
from rdkit import Chem

WORK = Path(__file__).resolve().parent
OUT = WORK / "msa_diag"
H = 2625.499639                                      # kJ/mol per hartree
BASES = ["def2-tzvp", "def2-tzvpp", "def2-qzvpp"]
cache_path = OUT / "dft_cache.json"
cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}


def atoms(m, idx, ghost=()):
    p = m.GetConformer().GetPositions()
    return [(("ghost-" if i in ghost else "") + m.GetAtomWithIdx(i).GetSymbol(), tuple(p[i])) for i in idx]


def scf(key, atom, basis):
    if key in cache:
        return cache[key]["e"]
    mol = gto.M(atom=atom, basis=basis, charge=0, spin=0, verbose=0, max_memory=20000)
    mf = cdft.RKS(mol, xc="wb97m-v")
    mf.nlc = False
    mf.grids.level = 3
    mf.conv_tol = 1e-9
    t = time.time()
    e = float(mf.kernel())
    assert mf.converged, key
    cache[key] = {"e": e, "nao": mol.nao, "seconds": round(time.time() - t, 1), "engine": "pyscf CPU"}
    cache_path.write_text(json.dumps(cache, indent=1))
    print(f"  {key}: {e:.10f} Eh, {mol.nao} AO, {cache[key]['seconds']} s", flush=True)
    return e


def d3(atom):
    mol = gto.M(atom=[a for a in atom if not a[0].startswith("ghost")], basis="sto-3g", verbose=0)
    return float(cdft.RKS(mol, xc="wb97m-d3bj").get_dispersion())


def main():
    ms = {m.GetProp("_Name"): m for m in Chem.SDMolSupplier(str(OUT / "structures.sdf"), removeHs=False, sanitize=False)}
    ai = json.loads((OUT / "aimnet.json").read_text())
    mono = ms["msa_monomer"]
    n1 = mono.GetNumAtoms()
    A, B = list(range(n1)), list(range(n1, 2 * n1))
    out = {"label": "methanesulfonic acid diagnostic: wB97M-D3(BJ) single points at AIMNet2+Coulomb+D3 geometries, "
                    "gas phase; energies in kJ/mol", "dimers": []}
    d3_mono = d3(atoms(mono, A))
    for d in ai["dimers"]:
        m = ms[d["name"]]
        d3_ab, d3_a, d3_b = d3(atoms(m, A + B)), d3(atoms(m, A)), d3(atoms(m, B))
        row = {"name": d["name"], "hbonds": d["hbonds"],
               "AIMNet2_binding": d["binding_full_kJ"],
               "AIMNet2_binding_without_D3": d["binding_full_kJ"] - d["binding_d3_kJ"],
               "AIMNet2_D3_binding": d["binding_d3_kJ"],
               "DFT_D3_binding": (d3_ab - 2 * d3_mono) * H}
        for b in BASES:
            e_m = scf(f"msa_monomer|{b}", atoms(mono, A), b)
            e_ab = scf(f"{d['name']}|AB|{b}", atoms(m, A + B), b)
            e_a = scf(f"{d['name']}|A|{b}", atoms(m, A), b)
            e_b = scf(f"{d['name']}|B|{b}", atoms(m, B), b)
            e_ag = scf(f"{d['name']}|A_ghostB|{b}", atoms(m, A + B, ghost=B), b)
            e_bg = scf(f"{d['name']}|B_ghostA|{b}", atoms(m, A + B, ghost=A), b)
            disp = (d3_ab - 2 * d3_mono) * H
            row[f"DFT_{b}_binding"] = (e_ab - 2 * e_m) * H + disp
            row[f"DFT_{b}_binding_CP"] = ((e_ab - e_ag - e_bg) + (e_a - e_m) + (e_b - e_m)) * H + disp
            row[f"DFT_{b}_BSSE"] = row[f"DFT_{b}_binding_CP"] - row[f"DFT_{b}_binding"]
        out["dimers"].append(row)
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    (OUT / "comparison.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
