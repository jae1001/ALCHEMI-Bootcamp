"""Shared functions of the Pemion trimer study, for scripts that run outside the notebook.

The same definitions as cells 3 to 5 of pemion-trimer.ipynb (torsions, the qualified potential, the chemical-state
check), gathered so that an unattended run uses exactly the tested code. Model: sPPB_type_research_trimer.
"""
from __future__ import annotations

import json
import os
import sys
from collections import deque
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.hooks import DynamicsContext
from nvalchemi.models import AIMNet2Wrapper, PipelineGroup, PipelineModelWrapper, PipelineStep
from nvalchemi.models.dftd3 import DFTD3ModelWrapper
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
sys.path.insert(0, str((WORK.parent.parent / "notebooks").resolve()))   # course helpers
from build_pemion_trimer import build  # noqa: E402
from helpers import agent04 as course04  # noqa: E402

MODEL_ID = "sPPB_type_research_trimer"
CHECKPOINT_NAME = "aimnet2-wb97m-d3_0"
# float64 shift weights are read straight from the cached checkpoint: AIMNET_CACHE_DIR (set by environment/runtime.env),
# falling back to the Brev layout used for the runs recorded here
CHECKPOINT_PATH = Path(os.environ.get("AIMNET_CACHE_DIR", "/home/ubuntu/workspace/.alchemi-runtime/aimnet")) / "aimnet2_wb97m_d3_0.pt"
COULOMB_CUTOFF = 100.0
EV_TO_KJ = 96.48533212


# ----------------------------------------------------------------------------------------------- graphs and maps
def load_meta(isomer_id):
    return json.loads((WORK / "structures" / f"{isomer_id}.json").read_text())


def with_h(word):
    """The isomer's graph with explicit H; heavy atoms keep their manifest maps, H get 10000 + index."""
    m, _ = build(word)
    h = Chem.AddHs(m)
    for a in h.GetAtoms():
        if not a.GetAtomMapNum():
            a.SetAtomMapNum(10000 + a.GetIdx())
    return h


def map_index(mol):
    m2i = {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms()}
    assert len(m2i) == mol.GetNumAtoms()
    return m2i


def chart_quartets(meta, m2i, bridge="bridge_1"):
    b = next(x for x in meta["bridges"] if x["name"] == bridge)
    return np.array([[m2i[m] for m in q] for q in b["torsion_maps"]])


def embed(job):
    """One ETKDGv3 embedding (worker process): job = (word, seed) -> (word, seed, status, positions, seconds)."""
    import time
    word, seed = job
    h = with_h(word)
    p = AllChem.ETKDGv3()
    p.randomSeed, p.useRandomCoords, p.numThreads = int(seed), True, 1
    t0 = time.perf_counter()
    cid = AllChem.EmbedMolecule(h, p)
    pos = h.GetConformer().GetPositions() if cid >= 0 else None
    return word, seed, cid, pos, time.perf_counter() - t0


# ----------------------------------------------------------------------------------------------- torsions
def dihedrals(pos, quartets):
    """Signed dihedral about b-c of each quartet (a, b, c, d), radians on [-pi, pi); differentiable."""
    p0, p1, p2, p3 = (pos[quartets[:, k]] for k in range(4))
    b1 = p2 - p1
    b1 = b1 / b1.norm(dim=-1, keepdim=True)
    v = (p0 - p1) - ((p0 - p1) * b1).sum(-1, keepdim=True) * b1
    w = (p3 - p2) - ((p3 - p2) * b1).sum(-1, keepdim=True) * b1
    x = (v * w).sum(-1)
    y = (torch.cross(b1, v, dim=-1) * w).sum(-1)
    return torch.remainder(torch.atan2(y, x) + torch.pi, 2 * torch.pi) - torch.pi


def torsions_deg(pos, quartets):
    return np.degrees(dihedrals(torch.as_tensor(np.asarray(pos, dtype=float)), torch.as_tensor(quartets)).numpy())


def moving_side(mol, b, c):
    assert not mol.GetBondBetweenAtoms(int(b), int(c)).IsInRing()
    seen, todo = {int(c)}, deque([int(c)])
    while todo:
        i = todo.popleft()
        for n in mol.GetAtomWithIdx(i).GetNeighbors():
            j = n.GetIdx()
            if j != int(b) and j not in seen:
                seen.add(j)
                todo.append(j)
    assert int(b) not in seen
    return np.array(sorted(seen))


def set_torsion(pos, mol, quartet, target):
    """Rotate c's side of the acyclic bond b-c rigidly so that the quartet's dihedral becomes `target` (rad)."""
    a, b, c, d = quartet
    pos = np.array(pos, dtype=float)
    now = float(dihedrals(torch.as_tensor(pos), torch.as_tensor([quartet])))
    axis = pos[c] - pos[b]
    side = moving_side(mol, b, c)
    pos[side] = Rotation.from_rotvec((target - now) * axis / np.linalg.norm(axis)).apply(pos[side] - pos[b]) + pos[b]
    return pos


def set_chart(pos, mol, quartets, targets_rad):
    """Set all three chart torsions jointly, then remeasure them (the rotations are independent rigid moves)."""
    for q, t in zip(quartets, targets_rad):
        pos = set_torsion(pos, mol, q, t)
    return pos


# ----------------------------------------------------------------------------------------------- chemistry checks
def chemical_state(mol, pos):
    issues = []
    b = np.array([[x.GetBeginAtomIdx(), x.GetEndAtomIdx()] for x in mol.GetBonds()])
    length = np.linalg.norm(pos[b[:, 0]] - pos[b[:, 1]], axis=1)
    if length.min() < 0.85 or length.max() > 2.0:
        issues.append(f"bond length {length.min():.2f}-{length.max():.2f} A")
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    bonded = np.zeros_like(d, dtype=bool)
    bonded[b[:, 0], b[:, 1]] = bonded[b[:, 1], b[:, 0]] = True
    np.fill_diagonal(bonded, True)
    heavy = np.array([a.GetAtomicNum() > 1 for a in mol.GetAtoms()])
    close = (~bonded) & heavy[:, None] & heavy[None] & (d < 2.0)
    for i, j in np.argwhere(np.triu(close)):
        if len(Chem.GetShortestPath(mol, int(i), int(j))) <= 4:
            close[i, j] = close[j, i] = False
    if close.any():
        issues.append(f"{int(close.sum() // 2)} heavy-atom contacts < 2.0 A")
    oxy = [x.GetIdx() for x in mol.GetAtoms() if x.GetSymbol() == "O"]
    for a in mol.GetAtoms():
        if a.GetSymbol() == "H" and a.GetNeighbors()[0].GetSymbol() == "O":
            i, o = a.GetIdx(), a.GetNeighbors()[0].GetIdx()
            if d[i, o] > 1.2 or min(oxy, key=lambda k: d[i, k]) != o:
                issues.append(f"acid H {a.GetAtomMapNum()} off its oxygen")
    # Added 2 Dec 2026: AIMNet2 holes that basin hopping found and the tests above let through (two H fused, C-H or O-H
    # stretched towards another atom). wB97M-D3(BJ)/def2-SVP put one of them 2,231 kJ/mol above its partner. Every
    # threshold sits in an empty gap of the 7,096 accepted minima of rounds 1, 2 and basin hopping (screen_contacts.py):
    # sound minima have C-H <= 1.10 A, O-H <= 1.03 A and non-bonded H..H >= 1.5 A.
    sym = np.array([a.GetSymbol() for a in mol.GetAtoms()])
    for pair, lim in ((("C", "H"), 1.12), (("O", "H"), 1.05)):
        sel = [k for k, (i, j) in enumerate(b) if sorted((sym[i], sym[j])) == sorted(pair)]
        if sel and length[sel].max() > lim:
            issues.append(f"{pair[0]}-H bond {length[sel].max():.2f} A > {lim} A")
    hyd = sym == "H"
    far = Chem.GetDistanceMatrix(mol) >= 3                    # not bonded, not geminal (other fragments: 1e8)
    hh = np.triu(far & hyd[:, None] & hyd[None] & (d < 1.4), 1)
    if hh.any():
        issues.append(f"{int(hh.sum())} non-bonded H..H contacts < 1.4 A (min {d[hh].min():.2f} A)")
    return "intact" if not issues else "; ".join(issues)


def impossible(mol, pos, min_heavy=1.0):
    """Geometrically impossible proposal: two heavy atoms closer than 1.0 A (the test run showed 0.7-1.0 A overlaps
    tearing bonds apart under the restrained relaxation, so they are rejected and recorded, not relaxed)."""
    heavy = np.array([a.GetAtomicNum() > 1 for a in mol.GetAtoms()])
    p = pos[heavy]
    d = np.linalg.norm(p[:, None] - p[None], axis=-1) + np.eye(len(p)) * 10
    return float(d.min()) < min_heavy


# ----------------------------------------------------------------------------------------------- the potential
class Coulomb64(course04.DirectCoulombAdapter):
    """The course's finite 1/r Coulomb term fed by AIMNet2's partial charges, summed in float64."""

    def adapt_input(self, data, **kwargs):
        inputs = super().adapt_input(data, **kwargs)
        inputs["positions"] = inputs["positions"].double()
        inputs["partial_charges"] = inputs["partial_charges"].double()
        return inputs


def build_model(device):
    """AIMNet2 (float64 energy shifts restored) -> all-pairs float64 Coulomb, plus D3(BJ); as qualified in cell 4."""
    aim = AIMNet2Wrapper.from_checkpoint(CHECKPOINT_NAME, device=device).eval()
    shift = dict(aim.named_modules())["model.outputs.atomic_shift"].shifts
    w64 = torch.load(CHECKPOINT_PATH, weights_only=False, map_location="cpu")["state_dict"]["outputs.atomic_shift.shifts.weight"]
    shift.to(torch.float64)
    with torch.no_grad():
        shift.weight.copy_(w64.to(device))
    assert shift.weight.dtype == torch.float64 and torch.equal(shift.weight.cpu(), w64)
    coul = Coulomb64(cutoff=COULOMB_CUTOFF).to(device).eval()
    d3 = DFTD3ModelWrapper(**course04.d3_settings()).to(device).eval()
    return PipelineModelWrapper(groups=[
        PipelineGroup(steps=[PipelineStep(aim, wire={"charges": "partial_charges"}), coul], use_autograd=True),
        PipelineGroup(steps=[d3]),
    ]).to(device).eval()


def check_extent(batch):
    for g in range(batch.num_graphs):
        p = batch.positions[batch.batch_ptr[g]:batch.batch_ptr[g + 1]]
        span = float(torch.cdist(p, p).max())
        if span > COULOMB_CUTOFF - 1.0:
            raise ValueError(f"molecule {g} spans {span:.1f} A, beyond the all-pairs Coulomb cutoff")


def evaluate_batch(model, batch):
    """Physical energy (eV per molecule, float64) and forces (eV/A) from fresh neighbor lists; the batch is copied."""
    check_extent(batch)
    b = batch.clone()
    for hook in model.make_neighbor_hooks():
        hook(DynamicsContext(batch=b, model=model), DynamicsStage.BEFORE_COMPUTE)
    out = model(b)
    return out["energy"].detach().reshape(-1).double(), out["forces"].detach()


def to_atomic_data(mol, pos, device, simulation_id=None):
    atoms = Atoms([a.GetSymbol() for a in mol.GetAtoms()], positions=np.asarray(pos, dtype=float))
    atoms.info["charge"] = Chem.GetFormalCharge(mol)
    data = AtomicData.from_atoms(atoms, device=device)
    if simulation_id is not None:                         # per-molecule fields used by refilled FusedStage runs
        dev = data.positions.device
        data.add_system_property("simulation_id", torch.tensor([[int(simulation_id)]], dtype=torch.long, device=dev))
        data.add_system_property("status", torch.zeros((1, 1), dtype=torch.long, device=dev))
    return data


def per_graph_fmax(batch, forces):
    ptr = batch.batch_ptr.long().tolist()
    return torch.stack([forces[ptr[g]:ptr[g + 1]].norm(dim=1).max() for g in range(batch.num_graphs)]).cpu().numpy()


# ----------------------------------------------------------------------------------------------- torsion restraint
class TorsionRestraint:
    """V_bias = sum_j kappa * [1 - cos(phi_j - phi_target_j)] on each molecule's three chart torsions.

    Added to the forces after every model call (AFTER_COMPUTE); the physical energy is never changed, and the
    bias energy of each molecule is kept in `last_bias` (eV). The batch must keep its composition (no refill).
    """
    stage = DynamicsStage.AFTER_COMPUTE
    frequency = 1

    def __init__(self, local_quartets, targets_rad, kappa=0.5):
        self.local_quartets = [np.asarray(q) for q in local_quartets]
        self.targets = torch.as_tensor(np.asarray(targets_rad, dtype=float))
        self.kappa = float(kappa)
        self.last_bias = None

    def __call__(self, ctx, stage):
        batch = ctx.batch
        offsets = batch.batch_ptr[:-1].long().tolist()
        q = torch.as_tensor(np.concatenate([lq + o for lq, o in zip(self.local_quartets, offsets)]),
                            dtype=torch.long, device=batch.positions.device)
        with torch.enable_grad():
            pos = batch.positions.detach().double().requires_grad_(True)
            phi = dihedrals(pos, q).reshape(batch.num_graphs, -1)
            v = self.kappa * (1 - torch.cos(phi - self.targets.to(pos.device))).sum(dim=1)
            grad, = torch.autograd.grad(v.sum(), pos)
        batch.forces.sub_(grad.to(batch.forces.dtype))
        self.last_bias = v.detach().cpu().numpy()
