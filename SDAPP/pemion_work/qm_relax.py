"""Relax one stored minimum at B97-3c (GGA B97 with def2-mTZVP, D3(BJ) and gCP; Grimme's composite method for
geometries) with geomeTRIC, on the GPU (gpu4pyscf, density-fitted J). Closed shell, charge from the SDF, gas phase.

Why B97-3c: the step 10 reversals (pmpmpm B0007, pppppp B0002/B0005) were single points at AIMNet2 geometries. A wB97M
relaxation of 380 atoms is out of reach on an A6000 (direct SCF, about 4 min per SVP cycle); B97-3c with density
fitting costs about 1 min per SCF cycle, and is designed for this job.

Restart-safe: every optimizer step (geometry, energy, gradient) is appended to qm/relax/<tag>_b973c_traj.xyz and
saved in qm/relax/<tag>_b973c_traj.npz; a re-run starts again from the last stored geometry (the optimizer's Hessian
history is lost, nothing else). On convergence it writes qm/relax/<tag>_b973c.sdf (molecule named <tag>, for
qm_single_point.py) and qm/relax/<tag>_b973c.json.

Early stop (12 Dec 2026): on these 380-atom trimers geomeTRIC's displacement criteria can stay unmet for days while
the geometry creeps along flat SO3H/ring modes at <0.1 kJ/mol per step. --finalize writes the same .sdf/.json from the
last stored step without any DFT, if the soft criterion holds (each of the last 3 steps |dE| < 0.1 kJ/mol, largest
atomic gradient < 2.5e-3 and rms gradient < 1.7e-3 Eh/bohr); the .json then has "converged": false and
"stopped_early" with the numbers. --check only tests the criterion (exit 0 if met). Stop the running qm_relax.py
after --finalize: the queue worker then finds the .json and goes on to the single points.
  python qm_relax.py --sdf qm/batch2.sdf --name pmpmpm_B0007 --tag pmpmpm_rx_B0007 --finalize

Runs in the QM environment (~/qm-venv), from pemion_work:
  python qm_relax.py --sdf qm/batch2.sdf --name pmpmpm_B0007 --tag pmpmpm_rx_B0007
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from types import MethodType

import cupy
import gpu4pyscf
import numpy as np
import pyscf
from gpu4pyscf import dft
from gpu4pyscf.drivers.dft_3c_driver import gen_disp_fun, gen_disp_grad_fun, parse_3c
from pyscf import lib
from pyscf.geomopt.geometric_solver import kernel as optimize
from pyscf.geomopt import geometric_solver

# pyscf's wrapper treats hessian="file:<path>" as "compute the analytic Hessian into <path>" (a multi-hour DFT Hessian
# for 380 atoms, which then fails in gpu4pyscf's DF code); pass the option through so geomeTRIC reads our file instead
geometric_solver._make_hessian = lambda g_scanner, hessian_option, tmpdir: hessian_option
from rdkit import Chem
from rdkit.Geometry import Point3D

from qm_single_point import load

WORK = Path(__file__).resolve().parent
BOHR = 0.52917721092
HARTREE_EV = 27.211386245988
LABEL = "sPPB_type_research_trimer; B97-3c relaxation (gpu4pyscf, DF-J) from the AIMNet2+Coulomb+D3 minimum"
# geomeTRIC criteria (Hartree, Hartree/bohr, Angstrom): Gaussian "loose", which keeps relative conformer energies
# to about 1 kJ/mol for floppy molecules while saving most of the tail of the optimization
CONV = {"convergence_energy": 1e-5, "convergence_grms": 1.7e-3, "convergence_gmax": 2.5e-3,
        "convergence_drms": 6.7e-3, "convergence_dmax": 1e-2}
SOFT = {"last_steps": 3, "max_abs_dE_kJ_mol": 0.1, "gmax_atom": 2.5e-3, "grms": 1.7e-3}
HARTREE_KJ = 2625.49964


def soft_criterion(steps):
    """(met, numbers) for the early-stop criterion on the stored trajectory (NaN placeholder frames are skipped)."""
    ok = np.isfinite(steps["energy"])
    e, g = steps["energy"][ok], steps["grad"][ok]
    n = SOFT["last_steps"]
    if len(e) < n + 1:
        return False, {"n_valid_steps": int(len(e))}
    de = np.diff(e[-(n + 1):]) * HARTREE_KJ
    gmax = float(np.linalg.norm(g[-1], axis=1).max())
    grms = float(np.sqrt((g[-1] ** 2).mean()))
    num = {"last_dE_kJ_mol": [round(float(x), 4) for x in de], "gmax_atom": gmax, "grms": grms, "criterion": SOFT}
    return bool(np.all(np.abs(de) < SOFT["max_abs_dE_kJ_mol"]) and gmax < SOFT["gmax_atom"] and grms < SOFT["grms"]), num


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdf", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--grids-level", type=int, default=2)
    ap.add_argument("--out", type=Path, default=WORK / "qm" / "relax")
    ap.add_argument("--no-aimnet-hessian", action="store_true",
                    help="start from geomeTRIC's model Hessian instead of the AIMNet2 Hessian (aimnet_hessian.py)")
    ap.add_argument("--finalize", action="store_true",
                    help="write .sdf/.json from the last stored step if the early-stop criterion holds (no DFT)")
    ap.add_argument("--check", action="store_true", help="only test the early-stop criterion; exit 0 if met")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.out / f"{a.tag}_b973c"
    m = load(a.sdf if a.sdf.is_absolute() else WORK / a.sdf, a.name)
    symbols = [x.GetSymbol() for x in m.GetAtoms()]
    start = m.GetConformer().GetPositions()
    traj_npz = Path(f"{stem}_traj.npz")
    steps = dict(np.load(traj_npz)) if traj_npz.exists() else {"pos": np.zeros((0, len(symbols), 3)),
                                                             "energy": np.zeros(0), "grad": np.zeros((0, len(symbols), 3))}
    pos0 = steps["pos"][-1] if len(steps["energy"]) else start
    print(f"{a.tag}: {len(symbols)} atoms; {'resuming after step ' + str(len(steps['energy'])) if len(steps['energy']) else 'starting'}",
          flush=True)
    if a.finalize or a.check:
        met, num = soft_criterion(steps)
        print(f"{a.tag}: early-stop criterion {'met' if met else 'NOT met'}: {num}", flush=True)
        if not met:
            raise SystemExit(1)
        if a.check:
            return
        last = np.flatnonzero(np.isfinite(steps["energy"]))[-1]
        write_outputs(a, m, start, steps, steps["pos"][last], float(steps["energy"][last]), False, None,
                      {**num, "step": int(last + 1), "note": "stopped before geomeTRIC's displacement criteria were met"})
        return

    xc, _, basis, _, (xd, _), xg = parse_3c("b973c")
    charge = Chem.GetFormalCharge(m)
    mol = pyscf.M(atom=list(zip(symbols, map(tuple, pos0))), basis=basis, charge=charge, spin=0, unit="Angstrom",
                  verbose=3, output=f"{stem}.log", max_memory=50000)
    mf = dft.RKS(mol, xc=xc).density_fit(auxbasis="def2-universal-jfit")
    mf.grids.level = a.grids_level
    mf.conv_tol = 1e-8
    mf.max_cycle = 100
    mf.get_dispersion = MethodType(gen_disp_fun(xd, xg), mf)
    mf.do_disp = lambda: True
    g = mf.nuc_grad_method()
    g.get_dispersion = MethodType(gen_disp_grad_fun(xd, xg), g)
    g.auxbasis_response = True
    # Grid response is required: without it the level-2 grid stays fixed in space, the gradient carries a spurious
    # torque (0.03-0.2 Eh on these trimers) and geomeTRIC stalls rotating fragments at gmax ~1e-2 (10 Dec 2026).
    g.grid_response = True
    # Keep the SCF on the same solution across restarts: save the orbitals each step and restart from them
    # (a fresh MINAO guess at the same geometry gave energies 2-110 kJ/mol higher on 9 Dec).
    mf.chkfile = f"{stem}.chk"
    if Path(mf.chkfile).exists() and len(steps["energy"]):
        from pyscf.lib import chkfile as chk
        d = chk.load(mf.chkfile, "scf")
        mf.mo_coeff, mf.mo_occ = cupy.asarray(d["mo_coeff"]), cupy.asarray(d["mo_occ"])
        print(f"SCF guess: orbitals from {mf.chkfile}", flush=True)
    scanner = g.as_scanner()
    # Rebind the D3+gCP hooks to the scanners: MethodType(..., mf) binds them to the original mf/g objects, whose mol
    # stays at the start geometry, so every later step used dispersion/gCP energies and gradients from the (re)start
    # geometry (found 10 Dec 2026: errors ~4e-3 Eh / 9e-4 Eh/bohr after a 3% stretch of a 21-atom test molecule).
    scanner.base.get_dispersion = MethodType(gen_disp_fun(xd, xg), scanner.base)
    scanner.get_dispersion = MethodType(gen_disp_grad_fun(xd, xg), scanner)
    t0 = [time.time()]

    def cb(env):   # after each optimizer step: store geometry (A), energy (Eh), gradient (Eh/bohr)
        p = np.asarray(env["mol"].atom_coords()) * BOHR
        steps["pos"] = np.concatenate([steps["pos"], p[None]])
        steps["energy"] = np.append(steps["energy"], float(env["energy"]))
        steps["grad"] = np.concatenate([steps["grad"], np.asarray(env["gradients"])[None]])
        np.savez(traj_npz.with_suffix(".tmp.npz"), **steps)
        traj_npz.with_suffix(".tmp.npz").replace(traj_npz)
        n, gr = len(steps["energy"]), np.asarray(env["gradients"])
        with open(f"{stem}_traj.xyz", "a") as f:
            f.write(f"{len(symbols)}\nstep {n} E {steps['energy'][-1]:.8f} Eh\n")
            f.writelines(f"{s} {x:.6f} {y:.6f} {z:.6f}\n" for s, (x, y, z) in zip(symbols, p))
        print(f"  step {n:4d}  E = {steps['energy'][-1]:.8f}  gmax {np.abs(gr).max():.2e}  "
              f"{time.time() - t0[0]:.0f} s", flush=True)
        t0[0] = time.time()

    extra = {}
    if not a.no_aimnet_hessian:   # starting Hessian from the AIMNet2 potential at the (re)start geometry, ALCHEMI env
        hfile = a.out / f"{a.tag}_aimnet_hessian.txt"
        xyz = f" --xyz-npz {traj_npz}" if len(steps["energy"]) else ""
        cmd = (f"cd {WORK.parent.parent} && set -a && . environment/runtime.env && set +a && cd {WORK} && "
               f"../../.venv/bin/python aimnet_hessian.py --sdf {a.sdf} --name {a.name}{xyz} --out {hfile}")
        r = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True)
        if r.returncode == 0 and hfile.exists():
            print(r.stdout.strip().splitlines()[-1], flush=True)
            extra["hessian"] = f"file:{hfile}"
        else:
            print(f"AIMNet2 Hessian failed (exit {r.returncode}); using geomeTRIC's model Hessian\n{r.stderr[-2000:]}",
                  flush=True)
    t_start = time.time()
    conv, mol_eq = optimize(scanner, assert_convergence=False, maxsteps=a.max_steps, callback=cb, **CONV, **extra)
    wall = time.time() - t_start
    e_final = float(scanner.base.e_tot)
    p_eq = mol_eq.atom_coords() * BOHR
    if not conv:
        raise SystemExit(f"{a.tag}: not converged in {a.max_steps} steps (resume to continue)")
    write_outputs(a, m, start, steps, p_eq, e_final, conv, wall)


def write_outputs(a, m, start, steps, p_eq, e_final, conv, wall, stopped_early=None):
    stem = a.out / f"{a.tag}_b973c"
    charge = Chem.GetFormalCharge(m)

    mm = Chem.Mol(m)
    conf = mm.GetConformer()
    for i, (x, y, z) in enumerate(p_eq):
        conf.SetAtomPosition(i, Point3D(float(x), float(y), float(z)))
    mm.SetProp("_Name", a.tag)
    for k in ("energy_eV",):        # the AIMNet2 energy belongs to the starting geometry
        if mm.HasProp(k):
            mm.ClearProp(k)
    mm.SetProp("b973c_energy_hartree", f"{e_final:.10f}")
    mm.SetProp("relaxed_from", f"{a.sdf}:{a.name}")
    w = Chem.SDWriter(f"{stem}.sdf")
    w.write(mm)
    w.close()

    d = p_eq - start
    rmsd = float(np.sqrt((d ** 2).sum(1).mean()))      # no superposition: the optimizer keeps the frame
    res = {"label": LABEL, "name": a.name, "tag": a.tag, "source_sdf": str(a.sdf),
           "word": m.GetProp("word") if m.HasProp("word") else a.tag.split("_")[0],
           "method": {"xc": "B97-3c (GGA_XC_B97_3C, def2-mTZVP, D3(BJ) with ATM, gCP)",
                      "scf": "RKS, density-fitted J (def2-universal-jfit) on GPU", "grids_level": a.grids_level,
                      "optimizer": "geomeTRIC (TRIC); starting Hessian from AIMNet2+Coulomb+D3 at each (re)start"
                                   if not a.no_aimnet_hessian else "geomeTRIC (TRIC)", "convergence": CONV, "charge": charge, "spin": 0,
                      "environment": "gas phase"},
           "converged": bool(conv), "e_final_hartree": e_final, "e_start_hartree": float(steps["energy"][0]),
           "relaxation_kJ_mol": (e_final - float(steps["energy"][0])) * HARTREE_KJ,
           "n_steps": int(len(steps["energy"])), "rmsd_from_start_A": rmsd,
           "max_displacement_A": float(np.linalg.norm(d, axis=1).max()),
           "wall_seconds_this_run": None if wall is None else round(wall, 1),
           "software": {"gpu4pyscf": gpu4pyscf.__version__, "pyscf": pyscf.__version__, "cupy": cupy.__version__,
                        "python": platform.python_version(),
                        "gpu": cupy.cuda.runtime.getDeviceProperties(0)["name"].decode()},
           "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if stopped_early:
        res["stopped_early"] = stopped_early
    Path(f"{stem}.json").write_text(json.dumps(res, indent=2))
    print(f"{a.tag}: {'converged' if conv else 'stopped early'} after {res['n_steps']} steps, relaxation {res['relaxation_kJ_mol']:.1f} kJ/mol, "
          f"RMSD {rmsd:.2f} A", flush=True)


if __name__ == "__main__":
    import os
    lib.num_threads(int(os.environ.get("QM_THREADS", 8)))
    main()
