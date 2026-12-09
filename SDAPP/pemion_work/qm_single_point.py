"""Quantum reference single point (gpu4pyscf) on one stored minimum: wB97M-D3(BJ), the level AIMNet2 wb97m-d3 was
trained at, closed shell, charge 0, gas phase, direct SCF on the GPU (the density-fitting tensor of a 380-atom molecule
would not fit in GPU memory). Writes qm/<name>_<basis>.json with the energy, SCF components, convergence and timing
per SCF cycle; the density is kept in qm/<name>_<basis>.chk so a larger basis can start from a projected density.

Runs in the separate QM environment (/home/ubuntu/workspace/.qm-venv: gpu4pyscf-cuda13x 1.9.3, pyscf, pyscf-dispersion,
rdkit), not the locked ALCHEMI environment.

  python qm_single_point.py --sdf production_round2/analysis/basins_lowest.sdf --name pmpmpm_B0000 --basis def2-svp
  python qm_single_point.py ... --basis def2-tzvp --guess-chk qm/pmpmpm_B0000_def2-svp.chk --max-cycle 4  (timing)
"""
from __future__ import annotations

import argparse
import gzip
import json
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import cupy
import gpu4pyscf
import numpy as np
import pyscf
from gpu4pyscf import dft
from pyscf import gto, lib
from rdkit import Chem

WORK = Path(__file__).resolve().parent
LABEL = "sPPB_type_research_trimer; quantum reference single point at the AIMNet2+Coulomb+D3 minimum geometry"


def load(sdf: Path, name: str):
    f = gzip.open(sdf) if sdf.suffix == ".gz" else open(sdf, "rb")
    for m in Chem.ForwardSDMolSupplier(f, removeHs=False, sanitize=False):
        if m is not None and m.GetProp("_Name") == name:
            return m
    raise SystemExit(f"{name} not found in {sdf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdf", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--basis", default="def2-tzvp")
    ap.add_argument("--xc", default="wb97m-d3bj")
    ap.add_argument("--grids-level", type=int, default=3)
    ap.add_argument("--conv-tol", type=float, default=1e-8)
    ap.add_argument("--max-cycle", type=int, default=60)
    ap.add_argument("--guess-chk", type=Path, help="chkfile of a converged smaller-basis run to project from")
    ap.add_argument("--out", type=Path, default=WORK / "qm")
    ap.add_argument("--tag", help="output file stem instead of --name (two SDFs can hold the same basin id)")
    a = ap.parse_args()
    a.out.mkdir(exist_ok=True)
    stem = a.out / f"{a.tag or a.name}_{a.basis}"
    m = load(a.sdf if a.sdf.is_absolute() else WORK / a.sdf, a.name)
    atoms = [(x.GetSymbol(), tuple(p)) for x, p in zip(m.GetAtoms(), m.GetConformer().GetPositions())]
    charge = Chem.GetFormalCharge(m)
    mol = gto.M(atom=atoms, basis=a.basis, charge=charge, spin=0, unit="Angstrom", verbose=4,
                output=str(stem) + ".log", max_memory=50000)
    mf = dft.RKS(mol, xc=a.xc)
    mf.grids.level = a.grids_level
    mf.conv_tol = a.conv_tol
    mf.max_cycle = a.max_cycle
    mf.chkfile = str(stem) + ".chk"
    cycles, t0 = [], [time.time()]

    def cb(env):
        now = time.time()
        cycles.append({"cycle": int(env["cycle"]), "e_tot": float(env["e_tot"]), "seconds": round(now - t0[0], 1)})
        t0[0] = now
        print(f"  cycle {env['cycle']:3d}  E = {float(env['e_tot']):.8f}  {cycles[-1]['seconds']:.1f} s", flush=True)

    mf.callback = cb
    dm0 = None
    if a.guess_chk:
        dm0 = mf.init_guess_by_chkfile(str(a.guess_chk), project=True)
    print(f"{a.name}: {mol.natm} atoms, {mol.nelectron} electrons, {mol.nao} basis functions ({a.basis}), "
          f"{a.xc}, grids level {a.grids_level}; guess {'projected from ' + a.guess_chk.name if dm0 is not None else 'minao'}",
          flush=True)
    t_start = time.time()
    e = mf.kernel(dm0=dm0)
    wall = time.time() - t_start
    s = mf.scf_summary
    res = {
        "label": LABEL, "name": a.name, "tag": a.tag, "source_sdf": str(a.sdf), "word": m.GetProp("word") if m.HasProp("word") else None,
        "aimnet_energy_eV": float(m.GetProp("energy_eV")) if m.HasProp("energy_eV") else None,
        "method": {"xc": a.xc, "basis": a.basis, "dispersion": "D3(BJ) via pyscf-dispersion (from the xc keyword)",
                   "scf": "RKS, direct J/K on GPU (no density fitting)", "grids_level": a.grids_level,
                   "conv_tol": a.conv_tol, "charge": charge, "spin": 0, "environment": "gas phase"},
        "converged": bool(mf.converged), "e_tot_hartree": float(e), "e_tot_eV": float(e) * 27.211386245988,
        "dispersion_hartree": float(np.sum(s.get("dispersion", 0.0))), "homo_lumo_gap_eV": float(s.get("gap", np.nan)),
        # only PySCF's own warning lines: at verbose 4 the log also echoes this script's source
        "overlap_eigenvectors_removed": sum(int(x) for x in re.findall(
            r"^WARN: (\d+) small eigenvectors of overlap matrix removed", Path(str(stem) + ".log").read_text(), re.M)),
        "guess": str(a.guess_chk) if a.guess_chk else "minao",
        "natm": mol.natm, "nao": mol.nao, "nelectron": mol.nelectron,
        "n_cycles": len(cycles), "wall_seconds": round(wall, 1), "cycles": cycles,
        "software": {"gpu4pyscf": gpu4pyscf.__version__, "pyscf": pyscf.__version__, "cupy": cupy.__version__,
                     "python": platform.python_version(),
                     "gpu": cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()},
        "gpu_peak_bytes": int(cupy.get_default_memory_pool().total_bytes()),
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    Path(str(stem) + ".json").write_text(json.dumps(res, indent=2))
    print(f"{a.name} {a.basis}: E = {e:.8f} Eh, converged {mf.converged}, {len(cycles)} cycles, {wall / 60:.1f} min",
          flush=True)


if __name__ == "__main__":
    import os
    lib.num_threads(int(os.environ.get("QM_THREADS", 8)))
    main()
