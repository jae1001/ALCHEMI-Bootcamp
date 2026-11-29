# Relax every crystal in one batched run, and time it beside 20 crystals relaxed one at a time
import time

import torch
from nvalchemi.dynamics import LBFGS, ConvergenceHook, FusedStage

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

force_threshold = 0.05   # eV/Å: a crystal is relaxed when the largest force on any atom is at or below this
max_steps = 500          # per-crystal step budget; a crystal that has not converged by then stops anyway


def relax(batch):
    """Relax all crystals of `batch` at fixed cell with L-BFGS; return the relaxed batch.

    The FusedStage gives every crystal a status and retires each one as soon as it converges,
    so finished crystals stop costing time while the others keep moving."""
    opt = LBFGS(
        model=mace_model,
        n_steps=max_steps,                                          # budget per crystal
        convergence_hook=ConvergenceHook.from_fmax(force_threshold),
        device_type=device.type,
    )
    fused = FusedStage(sub_stages=[(0, opt)], device_type=device.type)
    for hook in mace_model.make_neighbor_hooks():   # rebuild neighbors before every force call
        fused.register_hook(hook)
    with fused:
        return fused.run(batch, n_steps=max_steps + 1)  # overall cap: no run can go on forever


def timed_relax(batch):
    """Relax a copy of `batch` and return (relaxed batch, wall seconds), waiting for the GPU to finish."""
    work = batch.clone()            # crystal_batch itself stays at the rattled start
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    relaxed = relax(work)
    if device.type == "cuda":
        torch.cuda.synchronize()
    return relaxed, time.perf_counter() - start


def max_force_per_crystal(batch):
    """Largest force norm on any atom of each crystal, (n_crystals,) eV/Å, on the GPU."""
    norm = batch.forces.norm(dim=1)
    out = torch.zeros(batch.num_graphs, device=norm.device, dtype=norm.dtype)
    return out.scatter_reduce(0, batch.batch_idx.long(), norm, reduce="amax", include_self=False)


# 1. Warm-up, not timed: the first runs compile GPU kernels for the shapes they meet.
print("warm-up: one batched relaxation and one single crystal (not timed)")
timed_relax(crystal_batch)
timed_relax(crystal_batch.index_select([0]))

# 2. The batched run: all crystals in one relaxation.
relaxed_batch, batch_seconds = timed_relax(crystal_batch)
relaxed_max_force = max_force_per_crystal(relaxed_batch)
n_done = int((relaxed_max_force <= force_threshold).sum())
print(f"batched: {crystal_batch.num_graphs} crystals relaxed in {batch_seconds:.2f} s; "
      f"{n_done} of {crystal_batch.num_graphs} at or below {force_threshold} eV/Å, "
      f"largest remaining force {relaxed_max_force.max().item():.4f} eV/Å")

# 3. One at a time: 20 crystals, every tenth of the batch, each relaxed alone with the same settings.
single_index = list(range(0, crystal_batch.num_graphs, 10))[:20]
single_seconds = []
for k, i in enumerate(single_index, 1):
    one = crystal_batch.index_select([i])
    relaxed_one, seconds = timed_relax(one)
    single_seconds.append(seconds)
    print(f"  single {k:2d}/{len(single_index)}: crystal {i:3d}, {one.num_nodes:3d} atoms, {seconds:.3f} s, "
          f"largest force {max_force_per_crystal(relaxed_one).item():.4f} eV/Å")

projected = sum(single_seconds) / len(single_seconds) * crystal_batch.num_graphs
print(f"one by one, projected to {crystal_batch.num_graphs} crystals: {projected:.1f} s "
      f"(mean of {len(single_seconds)} timings x {crystal_batch.num_graphs}); "
      f"the batch is {projected / batch_seconds:.1f} times faster")
