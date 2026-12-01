"""Rebuild a qm/<tag>_<basis>.json for a single point whose SCF finished but whose JSON was not written (the first
version of the removed-overlap-vector count in qm_single_point.py matched its own source, which PySCF echoes into the
log at verbose 4, and crashed after the SCF). Reads the PySCF log (energies, convergence, gap, warnings), the cycle
timings from qm/run_qm_pair.log, and recomputes the D3(BJ) energy (geometry only, no SCF; it matches the in-SCF value
to all digits on pmpmpm_r12_B0000 def2-SVP). The JSON is marked "recovered_from_log". Runs in .qm-venv.

  python recover_qm_json.py --sdf production_round2/analysis/basins_lowest.sdf --name pmpmpm_B0000 \
      --tag pmpmpm_r12_B0000 --basis def2-tzvp --conv-tol 1e-6 --guess qm/pmpmpm_r12_B0000_def2-tzvp_timing4.chk
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from pathlib import Path

from pyscf import dft, gto
from rdkit import Chem

WORK = Path(__file__).resolve().parent
LABEL = "sPPB_type_research_trimer; quantum reference single point at the AIMNet2+Coulomb+D3 minimum geometry"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdf", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--basis", required=True)
    ap.add_argument("--conv-tol", type=float, required=True)
    ap.add_argument("--guess", default="minao")
    ap.add_argument("--xc", default="wb97m-d3bj")
    a = ap.parse_args()
    stem = WORK / "qm" / f"{a.tag}_{a.basis}"
    log = Path(str(stem) + ".log").read_text()
    conv = re.findall(r"^converged SCF energy = (-?\d+\.\d+)", log, re.M)
    if not conv:
        raise SystemExit(f"{stem}.log has no converged SCF energy; nothing to recover")
    e = float(conv[-1])
    gaps = re.findall(r"gap/eV = (\d+\.\d+)", log)
    warn = sum(int(x) for x in re.findall(r"^WARN: (\d+) small eigenvectors of overlap matrix removed", log, re.M))
    # per-cycle wall times printed by qm_single_point.py's callback into run_qm_pair.log, in the block of this job
    pair = (WORK / "qm" / "run_qm_pair.log").read_text()
    block = pair.split(f"{stem.name}.log", 1)[1].split("UTC] exit", 1)[0]
    cycles = [{"cycle": int(c), "e_tot": float(x), "seconds": float(s)}
              for c, x, s in re.findall(r"^\s+cycle\s+(\d+)\s+E = (-?\d+\.\d+)\s+(\d+\.\d+) s", block, re.M)]

    m = next(x for x in Chem.SDMolSupplier(str(WORK / a.sdf), removeHs=False, sanitize=False)
             if x is not None and x.GetProp("_Name") == a.name)
    mol = gto.M(atom=[(x.GetSymbol(), tuple(p)) for x, p in zip(m.GetAtoms(), m.GetConformer().GetPositions())],
                basis=a.basis, charge=Chem.GetFormalCharge(m), spin=0, verbose=0)
    disp = float(dft.RKS(mol, xc=a.xc).get_dispersion())
    res = {
        "label": LABEL, "name": a.name, "tag": a.tag, "source_sdf": str(a.sdf), "word": m.GetProp("word"),
        "aimnet_energy_eV": float(m.GetProp("energy_eV")),
        "method": {"xc": a.xc, "basis": a.basis, "dispersion": "D3(BJ) via pyscf-dispersion (from the xc keyword)",
                   "scf": "RKS, direct J/K on GPU (no density fitting)", "grids_level": 3,
                   "conv_tol": a.conv_tol, "charge": Chem.GetFormalCharge(m), "spin": 0, "environment": "gas phase"},
        "converged": True, "e_tot_hartree": e, "e_tot_eV": e * 27.211386245988,
        "dispersion_hartree": disp, "homo_lumo_gap_eV": float(gaps[-1]) if gaps else None,
        "overlap_eigenvectors_removed": warn, "guess": a.guess,
        "natm": mol.natm, "nao": mol.nao, "nelectron": mol.nelectron,
        "n_cycles": len(cycles), "wall_seconds": round(sum(c["seconds"] for c in cycles), 1), "cycles": cycles,
        "recovered_from_log": "SCF converged; JSON rebuilt from the PySCF log after the original script crashed "
                              "while writing it; dispersion recomputed from the geometry; wall_seconds = sum of cycles",
        "recovered_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    Path(str(stem) + ".json").write_text(json.dumps(res, indent=2))
    print(f"{stem.name}: E = {e:.10f} Eh, {len(cycles)} cycles, D3 {disp:.6f} Eh, {warn} overlap vectors removed")


if __name__ == "__main__":
    main()
