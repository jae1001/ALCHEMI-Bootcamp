# Starting velocities for MD: the relaxed crystals, reset to "not finished", at 300 K
import torch
from nvalchemi.dynamics import KB_EV, initialize_velocities
from nvalchemi.dynamics._ops.thermostat_utils import compute_kinetic_energy

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
target_temperature = 300.0   # K, the starting temperature of every crystal

# 1. What state relaxed_batch is in: the relaxation's FusedStage left every crystal with
#    status = 1, its exit status ("finished"), plus its own step counters. An MD engine treats a
#    system at or past its exit status as frozen, so with status 1 the atoms would not move.
print("relaxed_batch status:", torch.bincount(relaxed_batch.status.view(-1)).tolist(),
      "(count of crystals per status 0, 1, ...)")
print("velocities before:", "all zero" if bool((relaxed_batch.velocities == 0).all()) else "not zero")

# 2. A fresh copy for the MD: the relaxation's bookkeeping dropped, every crystal back at status 0,
#    so the MD engine will move all of them. relaxed_batch itself stays as the relaxation left it.
md_batch = relaxed_batch.clone(drop=["n_steps_counter_0", "reprime_pending"])
md_batch["status"] = torch.zeros_like(md_batch.status)

# 3. Thermal velocities: drawn from the Maxwell-Boltzmann distribution at the target temperature,
#    centre-of-mass motion removed (no crystal drifts as a whole), then rescaled so that each
#    crystal starts at exactly the target. Velocities are in sqrt(eV/amu), in place on the GPU.
n_crystals = md_batch.num_graphs
initialize_velocities(
    md_batch.velocities,
    md_batch.atomic_masses,
    torch.full((n_crystals,), target_temperature, dtype=md_batch.velocities.dtype, device=device),
    md_batch.batch_idx.to(torch.int32),
    random_seed=0,
    remove_com=True,
    rescale=True,
)

# 4. The starting temperature of each crystal from its kinetic energy (eV), T = 2 KE / (3 N kB),
#    the same 3N convention the rescale above uses. (Toolkit's compute_temperature returns kB*T in eV,
#    not K, so the conversion is written out here.)
kinetic_energy = compute_kinetic_energy(md_batch.velocities, md_batch.atomic_masses,
                                        md_batch.batch_idx.to(torch.int32), n_crystals)
start_temperature = 2 * kinetic_energy / (3 * md_batch.num_nodes_per_graph.to(kinetic_energy.dtype) * KB_EV)

print(f"md_batch: {n_crystals} crystals, {md_batch.num_nodes:,} atoms on {md_batch.device}, all at status 0")
print(f"start_temperature: ({n_crystals},) K; mean {start_temperature.mean().item():.2f}, "
      f"smallest {start_temperature.min().item():.2f}, largest {start_temperature.max().item():.2f} K")
