"""Relaxation engines shared by later scripts (run_bh.py): the same unrestrained FIRE2 -> L-BFGS protocol with refilled
batches and the same acceptance as run_study.py / run_round2.py, which keep their own copies as the record of what
those rounds ran."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
from nvalchemi.data import Batch
from nvalchemi.data.datapipes import InMemoryDataset
from nvalchemi.dynamics import FIRE2, LBFGS, ConvergenceHook, DynamicsStage, FusedStage, SizeAwareSampler
from rdkit import Chem

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
sys.path.insert(0, str((WORK.parent.parent / "notebooks").resolve()))
import pemion_lib as L  # noqa: E402
from helpers import agent07 as course07  # noqa: E402


def run_unrestrained(model, datas, S, n_atoms, device):
    """FIRE2 to S['fire_fmax'] then L-BFGS to S['final_fmax'], refilled batches.
    datas[j] must carry simulation_id j. Returns {j: (positions or None, fire steps, lbfgs steps)}."""
    n = len(datas)
    steps = torch.zeros(2, n, dtype=torch.long, device=device)

    class StepCount:
        stage = DynamicsStage.AFTER_STEP
        frequency = 1

        def __init__(self, which):
            self.which = which

        def __call__(self, ctx, stage):
            m = ctx.batch.num_graphs
            ids = ctx.batch.simulation_id.reshape(-1)[:m].long()
            act = ctx.active_graph_mask
            steps[self.which].index_add_(0, ids, torch.ones_like(ids) if act is None else act[:m].long())

    waiting = InMemoryDataset(Batch.from_data_list(datas).to(device), device=device)
    sampler = SizeAwareSampler(waiting, max_batch_size=S["batch_size"], max_atoms=S["batch_size"] * n_atoms)
    sink = course07.CudaCompletionSink(capacity=n, device=device)
    fire = FIRE2(model=model, dt=0.1, n_steps=S["fire_steps"],
                 convergence_hook=ConvergenceHook.from_fmax(S["fire_fmax"]), device_type="cuda")
    lbfgs = LBFGS(model=model, n_steps=S["final_steps"],
                  convergence_hook=ConvergenceHook.from_fmax(S["final_fmax"]), device_type="cuda")
    fire.register_hook(StepCount(0))
    lbfgs.register_hook(StepCount(1))
    fused = FusedStage(sub_stages=[(0, fire), (1, lbfgs)], sampler=sampler, sinks=[sink],
                       refill_frequency=S["refill_every"], device_type="cuda")
    for h in model.make_neighbor_hooks():
        fused.register_hook(h)
    with fused:
        fused.run(n_steps=n * (S["fire_steps"] + S["final_steps"]) + 100)
    done = sink.read()
    done = [done] if isinstance(done, Batch) else list(done)
    result = {}
    for b in done:
        ptr = b.batch_ptr.long().tolist()
        p = b.positions.detach().cpu().double().numpy()
        ids = b.simulation_id.reshape(-1)[:b.num_graphs].long().tolist()
        for g, i in enumerate(ids):
            result[i] = p[ptr[g]:ptr[g + 1]]
    return {i: (result.get(i), int(steps[0, i]), int(steps[1, i])) for i in range(n)}


def evaluate(model, mols_by_row, positions, S, device):
    """Fresh physical energies (eV) and per-molecule fmax (eV/A) for a list of (mol, positions)."""
    energy, fmax = [], []
    for s in range(0, len(positions), S["batch_size"]):
        b = Batch.from_data_list([L.to_atomic_data(m, p, device)
                                  for m, p in zip(mols_by_row[s:s + S["batch_size"]], positions[s:s + S["batch_size"]])])
        e, f = L.evaluate_batch(model, b)
        energy += [float(x) for x in e]
        fmax += [float(x) for x in L.per_graph_fmax(b, f)]
    return energy, fmax


def to_mol(template, p, name, props=None):
    m = Chem.Mol(template)
    conf = Chem.Conformer(m.GetNumAtoms())
    for i, xyz in enumerate(np.asarray(p)):
        conf.SetAtomPosition(i, xyz.tolist())
    m.RemoveAllConformers()
    m.AddConformer(conf, assignId=True)
    m.SetProp("_Name", name)
    for k, v in (props or {}).items():
        m.SetProp(k, str(v))
    m.SetProp("MODEL", L.MODEL_ID + "; AIMNet2+Coulomb+D3, provisional (no quantum reference)")
    return m
