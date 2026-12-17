"""wB97M-D3(BJ) energy and nuclear gradient (forces) for a structure that already has a single point from
qm_single_point.py: same geometry, functional, basis and grids; the SCF restarts from that run's converged .chk (or
from this run's own .chk after an interruption), so it needs only a few cycles before the gradient.

Purpose: force labels for fine-tuning AIMNet2 on the pemion trimers (step 11). One 380-atom structure gives 1,140 force
components against a single energy.

Writes qm/<tag>_<basis>_grad.json (energy, settings, timings) and qm/<tag>_<basis>_grad.npz (symbols, positions in
Angstrom, energy in Hartree, gradient in Hartree/bohr, forces in eV/Angstrom). QM environment, from pemion_work:
  python qm_gradient.py qm/pmpmpm_b2_B0007_def2-tzvp.json
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cupy
import gpu4pyscf
import numpy as np
import pyscf
from gpu4pyscf import dft
from pyscf import gto, lib

from qm_single_point import load

WORK = Path(__file__).resolve().parent
HARTREE_EV, BOHR = 27.211386245988, 0.52917721092


def main(sp_json: Path, df: bool = False, suffix: str = ""):
    sp = json.loads(sp_json.read_text())
    tag = sp["tag"] or sp["name"]
    basis, xc = sp["method"]["basis"], sp["method"]["xc"]
    stem = WORK / "qm" / f"{tag}_{basis}_grad{suffix}"
    sdf = Path(sp["source_sdf"])
    m = load(sdf if sdf.is_absolute() else WORK / sdf, sp["name"])
    symbols = [x.GetSymbol() for x in m.GetAtoms()]
    pos = m.GetConformer().GetPositions()
    mol = gto.M(atom=list(zip(symbols, map(tuple, pos))), basis=basis, charge=sp["method"]["charge"], spin=0,
                unit="Angstrom", verbose=4, output=f"{stem}.log", max_memory=50000)
    assert mol.natm == sp["natm"] and mol.nao == sp["nao"]
    mf = dft.RKS(mol, xc=xc)
    if df:   # 15 Dec 2026: direct J/K took 6 h per 380-atom structure (2.4 h SCF + 3.7 h gradient) on an A6000
        mf = mf.density_fit(auxbasis="def2-universal-jkfit")
    mf.grids.level = sp["method"]["grids_level"]
    mf.conv_tol = 1e-8                     # tighter than the 1e-6 single point: the gradient needs a tight density
    mf.max_cycle = 60
    own = Path(f"{stem}.chk")
    guess = own if own.exists() else WORK / "qm" / f"{tag}_{basis}.chk"
    keep = Path(f"{stem}.guess.chk")       # the run rewrites its own .chk from cycle 0, so read the guess from a copy
    mf.chkfile = str(own)
    if guess.exists():
        if guess == own:
            keep.write_bytes(own.read_bytes())
        dm0 = mf.init_guess_by_chkfile(str(keep if guess == own else guess), project=False)
    else:                                  # some early single points kept no .chk (14 Dec 2026): full SCF from minao
        mf.max_cycle = 100
        dm0, guess = None, Path("minao")
    t = [time.time()]

    def cb(env):
        print(f"  cycle {env['cycle']:3d}  E = {float(env['e_tot']):.10f}  {time.time() - t[0]:.0f} s", flush=True)
        t[0] = time.time()

    mf.callback = cb
    print(f"{tag}: {mol.natm} atoms, {mol.nao} AOs, {xc}/{basis}; guess from {guess.name}", flush=True)
    t0 = time.time()
    e = mf.kernel(dm0=dm0)
    t_scf = time.time() - t0
    if not mf.converged:
        raise SystemExit(f"{tag}: SCF not converged")
    t0 = time.time()
    gm = mf.nuc_grad_method()
    if df:
        gm.auxbasis_response = True
    g = gm.kernel()
    g = g.get() if isinstance(g, cupy.ndarray) else np.asarray(g)
    t_grad = time.time() - t0
    forces = -g * HARTREE_EV / BOHR
    np.savez(f"{stem}.npz", symbols=np.array(symbols), positions_A=pos, energy_hartree=float(e), gradient_hartree_bohr=g,
             forces_eV_A=forces)
    res = {"tag": tag, "name": sp["name"], "source_sdf": sp["source_sdf"], "word": sp.get("word"),
           "single_point_json": str(sp_json.name), "method": {**sp["method"], "conv_tol": 1e-8,
                                                              **({"scf": "RKS, density-fitted J/K (def2-universal-jkfit) "
                                                                         "on GPU, auxbasis response"} if df else {})},
           "e_tot_hartree": float(e), "e_single_point_hartree": sp["e_tot_hartree"],
           "e_difference_microhartree": (float(e) - sp["e_tot_hartree"]) * 1e6,
           "max_force_eV_A": float(np.linalg.norm(forces, axis=1).max()),
           "rms_force_eV_A": float(np.sqrt((forces ** 2).sum(1).mean())),
           "net_force_eV_A": float(np.linalg.norm(forces.sum(0))),
           "scf_cycles": int(mf.cycles) if hasattr(mf, "cycles") else None,
           "scf_seconds": round(t_scf, 1), "gradient_seconds": round(t_grad, 1),
           "software": {"gpu4pyscf": gpu4pyscf.__version__, "pyscf": pyscf.__version__, "cupy": cupy.__version__,
                        "python": platform.python_version(),
                        "gpu": cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()},
           "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    Path(f"{stem}.json").write_text(json.dumps(res, indent=2))
    keep.unlink(missing_ok=True)
    if (WORK / "qm" / f"{tag}_{basis}.chk").exists():   # 0.6 GB each; the disk filled up on 17 Dec 2026
        own.unlink(missing_ok=True)
    print(f"{tag}: E = {e:.10f} (single point {sp['e_tot_hartree']:.10f}), max |F| {res['max_force_eV_A']:.3f} eV/A, "
          f"SCF {t_scf / 60:.0f} min, gradient {t_grad / 60:.0f} min", flush=True)


if __name__ == "__main__":
    lib.num_threads(int(os.environ.get("QM_THREADS", 8)))
    # usage: qm_gradient.py <single point json> [--df] [--suffix S]   (env QM_GRAD_DF=1 also selects --df)
    args = sys.argv[1:]
    df = "--df" in args or os.environ.get("QM_GRAD_DF") == "1"
    suffix = args[args.index("--suffix") + 1] if "--suffix" in args else ""
    main(Path(args[0]), df=df, suffix=suffix)
