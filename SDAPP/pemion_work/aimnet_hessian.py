"""Cartesian Hessian of the qualified potential (AIMNet2+Coulomb+D3, sPPB_type_research_trimer) at one geometry, by
central finite differences of the forces, written for geomeTRIC's `hessian="file:<path>"` (Hartree/bohr^2, 3N x 3N,
np.savetxt). Used by qm_relax.py as the starting Hessian of the B97-3c relaxations: geomeTRIC otherwise starts from a
model Hessian and spends many steps learning the curvature of 1,140 coordinates.

The geometry need not be an AIMNet2 minimum, so the Hessian is made positive definite (eigenvalues below FLOOR raised to
FLOOR, absolute values otherwise), as a minimiser's starting Hessian should be.

ALCHEMI environment, from pemion_work:
  python aimnet_hessian.py --sdf qm/batch2.sdf --name pmpmpm_B0007 --xyz-npz qm/relax/pmpmpm_rx_B0007_b973c_traj.npz \
      --out qm/relax/pmpmpm_rx_B0007_hessian.txt
(without --xyz-npz the SDF geometry is used; with it, the last stored step).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from nvalchemi.data import Batch
from rdkit import Chem

import pemion_lib as L

HARTREE_EV, BOHR = 27.211386245988, 0.52917721092
STEP = 0.005           # Angstrom
FLOOR = 1e-3           # Hartree/bohr^2 (about 0.1 eV/A^2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdf", type=Path, required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--xyz-npz", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--batch", type=int, default=48)
    a = ap.parse_args()
    mol = next(m for m in Chem.ForwardSDMolSupplier(open(a.sdf, "rb"), removeHs=False, sanitize=False)
               if m is not None and m.GetProp("_Name") == a.name)
    pos = np.load(a.xyz_npz)["pos"][-1] if a.xyz_npz else mol.GetConformer().GetPositions()
    n3 = 3 * len(pos)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = L.build_model(dev)
    t0 = time.time()
    disp = []
    for k in range(n3):
        for s in (+1, -1):
            p = pos.copy()
            p.flat[k] += s * STEP
            disp.append(p)
    F = []
    for i in range(0, len(disp), a.batch):
        b = Batch.from_data_list([L.to_atomic_data(mol, p, dev) for p in disp[i:i + a.batch]])
        _, f = L.evaluate_batch(model, b)
        F.append(f.double().cpu().numpy().reshape(-1, n3))
    F = np.concatenate(F)                                   # (2*n3, n3), eV/A
    H = -(F[0::2] - F[1::2]) / (2 * STEP)                   # eV/A^2
    H = 0.5 * (H + H.T) * BOHR ** 2 / HARTREE_EV            # Hartree/bohr^2
    w, v = np.linalg.eigh(H)
    n_neg = int((w < 0).sum())
    w2 = np.maximum(np.abs(w), FLOOR)
    Hpd = (v * w2) @ v.T
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(a.out, Hpd)
    print(f"{a.name}: Hessian {n3}x{n3} in {time.time() - t0:.0f} s; {n_neg} negative eigenvalues (lowest {w[0]:.2e}), "
          f"{int((np.abs(w) < FLOOR).sum())} below the floor; written {a.out}", flush=True)


if __name__ == "__main__":
    main()
