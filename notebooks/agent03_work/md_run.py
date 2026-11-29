# A short MD with no thermostat (NVE): total energy of each crystal over time
import time

import torch
from nvalchemi.dynamics import NVE, DynamicsStage
from nvalchemi.dynamics._ops.thermostat_utils import compute_kinetic_energy
from nvalchemi.hooks import HookContext

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dt_fs = 1.0          # timestep, fs
n_md_steps = 500     # 500 fs in all
save_every = 5       # save the energies every 5 steps (5 fs): 101 rows including t = 0
n_crystals = md_batch.num_graphs
batch_idx32 = md_batch.batch_idx.to(torch.int32)


def total_energy(batch, potential):
    """Total energy per crystal, (n_crystals,) eV: potential energy from the model + kinetic energy."""
    kinetic = compute_kinetic_energy(batch.velocities, batch.atomic_masses, batch_idx32, n_crystals)
    return potential.reshape(-1).detach() + kinetic


class EnergyRecorder:
    """Every `save_every` steps, keep the total energy of each crystal as a GPU tensor.

    Rows stay on the GPU during the run (no host copy in the step loop); they are stacked after it.
    step_count is 0-based at AFTER_STEP, so the time after the step is (step_count + 1) * dt."""
    stage = DynamicsStage.AFTER_STEP
    frequency = 1

    def __init__(self):
        self.steps, self.rows = [], []

    def __call__(self, ctx, stage):
        step = ctx.step_count + 1
        if step % save_every == 0:
            self.steps.append(step)
            self.rows.append(total_energy(ctx.batch, ctx.batch.energy))
        if step % 100 == 0:
            print(f"  step {step}/{n_md_steps}  ({step * dt_fs:.0f} fs)")


# 1. The batch to move: a copy of md_batch, so md_batch keeps its starting velocities.
nve_batch = md_batch.clone()

# 2. The row at t = 0: one model call on the starting positions, plus the starting kinetic energy.
for hook in mace_model.make_neighbor_hooks():
    hook(HookContext(batch=nve_batch, model=mace_model), DynamicsStage.BEFORE_COMPUTE)
recorder = EnergyRecorder()
recorder.steps.append(0)
recorder.rows.append(total_energy(nve_batch, mace_model(nve_batch)["energy"]))

# 3. NVE: velocity Verlet with no thermostat, so nothing adds or removes energy.
nve = NVE(model=mace_model, dt=dt_fs, n_steps=n_md_steps, device_type=device.type)
for hook in mace_model.make_neighbor_hooks():   # rebuild neighbors before every force call
    nve.register_hook(hook)
nve.register_hook(recorder)

print(f"NVE: {n_crystals} crystals, {n_md_steps} steps of {dt_fs} fs, energies every {save_every} steps")
start = time.perf_counter()
with nve:
    nve_batch = nve.run(nve_batch)
if device.type == "cuda":
    torch.cuda.synchronize()
print(f"done in {time.perf_counter() - start:.1f} s")

# 4. The outputs: one row per saved time, one column per crystal.
time_fs = torch.tensor(recorder.steps, dtype=torch.float64) * dt_fs       # (n_saved,) fs
crystal_energy = torch.stack(recorder.rows)                               # (n_saved, n_crystals) eV, on the GPU

drift = (crystal_energy - crystal_energy[0]).abs().max(dim=0).values / md_batch.num_nodes_per_graph
print(f"time_fs {tuple(time_fs.shape)}, 0 to {time_fs[-1].item():.0f} fs; crystal_energy {tuple(crystal_energy.shape)} on {crystal_energy.device}")
print(f"largest change in total energy per atom: median {1e3 * drift.median().item():.3f}, "
      f"largest {1e3 * drift.max().item():.3f} meV/atom")
