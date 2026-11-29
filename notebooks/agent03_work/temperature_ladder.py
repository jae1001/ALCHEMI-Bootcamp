# A ladder of temperatures in one batch: copies of one copper crystal, each held at its own temperature
import time

import numpy as np
import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import NVTLangevin, DynamicsStage, initialize_velocities
from nvalchemi.hooks import HookContext

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

dt_fs = 1.0           # timestep, fs
n_ladder_steps = 300  # 300 fs in all
save_every = 5        # save the energies every 5 steps: 61 rows including t = 0
friction = 0.01       # Langevin friction, 1/fs: the thermostat pulls each copy to its temperature over ~100 fs

# 1. The crystal and its copies: fcc copper, 64 atoms, every atom on its lattice site.
copper = helpers.load_copper_crystal()
copper.info["charge"] = 0
copy_data = AtomicData.from_atoms(copper, device=device)
ladder_batch = Batch.from_data_list([copy_data] * n_temperatures)   # same positions and atoms in every copy

# 2. The varied setting: one temperature per copy, from cold to far too hot, a constant ratio apart.
replica_temperature = torch.tensor(np.geomspace(100.0, 5000.0, n_temperatures),
                                   dtype=ladder_batch.positions.dtype, device=device)   # (n_temperatures,) K
print("temperatures, K:", ", ".join(f"{t:.0f}" for t in replica_temperature.tolist()))

# 3. Each copy starts moving at its own temperature (centre-of-mass motion removed, rescaled exactly).
initialize_velocities(ladder_batch.velocities, ladder_batch.atomic_masses, replica_temperature,
                      ladder_batch.batch_idx.to(torch.int32), random_seed=0, remove_com=True, rescale=True)

n_atoms = ladder_batch.num_nodes_per_graph.to(ladder_batch.positions.dtype)   # 64 for every copy


class PotentialRecorder:
    """Every `save_every` steps, keep each copy's potential energy per atom as a GPU tensor."""
    stage = DynamicsStage.AFTER_STEP
    frequency = 1

    def __init__(self):
        self.steps, self.rows = [], []

    def __call__(self, ctx, stage):
        step = ctx.step_count + 1          # step_count is 0-based at AFTER_STEP
        if step % save_every == 0:
            self.steps.append(step)
            self.rows.append(ctx.batch.energy.reshape(-1).detach() / n_atoms)
        if step % 100 == 0:
            print(f"  step {step}/{n_ladder_steps}  ({step * dt_fs:.0f} fs)")


# 4. The row at t = 0: the crystal before the first step, from one model call.
for hook in mace_model.make_neighbor_hooks():
    hook(HookContext(batch=ladder_batch, model=mace_model), DynamicsStage.BEFORE_COMPUTE)
recorder = PotentialRecorder()
recorder.steps.append(0)
recorder.rows.append(mace_model(ladder_batch)["energy"].reshape(-1).detach() / n_atoms)

# 5. Langevin MD: one engine, one batch, a different temperature per copy, all in the same model calls.
nvt = NVTLangevin(model=mace_model, dt=dt_fs, temperature=replica_temperature, friction=friction,
                  random_seed=0, n_steps=n_ladder_steps, device_type=device.type)
for hook in mace_model.make_neighbor_hooks():   # rebuild neighbors before every force call
    nvt.register_hook(hook)
nvt.register_hook(recorder)

print(f"NVT Langevin: {n_temperatures} copies x {copper.get_chemical_formula()} ({len(copper)} atoms), "
      f"{n_ladder_steps} steps of {dt_fs} fs, friction {friction} 1/fs")
start = time.perf_counter()
with nvt:
    ladder_batch = nvt.run(ladder_batch)
if device.type == "cuda":
    torch.cuda.synchronize()
print(f"done in {time.perf_counter() - start:.1f} s")

# 6. The outputs.
ladder_time_fs = torch.tensor(recorder.steps, dtype=torch.float64) * dt_fs   # (n_saved,) fs
replica_energy = torch.stack(recorder.rows)                                  # (n_saved, n_temperatures) eV/atom
rise = 1e3 * (replica_energy[-1] - replica_energy[0])
print(f"ladder_time_fs {tuple(ladder_time_fs.shape)}, 0 to {ladder_time_fs[-1].item():.0f} fs; "
      f"replica_energy {tuple(replica_energy.shape)} eV/atom on {replica_energy.device}")
print("energy above the start at the end, meV/atom:", ", ".join(f"{r:.1f}" for r in rise.tolist()))
