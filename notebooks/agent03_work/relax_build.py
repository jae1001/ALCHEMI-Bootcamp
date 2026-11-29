# Rattled crystals in one Batch, MACE-MPA-0 with cuEquivariance, and the largest force on each crystal
import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.hooks import HookContext
from nvalchemi.models.mace import MACEWrapper

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. The crystals (periodic ASE Atoms with their cells) -> AtomicData on the GPU -> one Batch.
#    from_atoms carries each crystal's cell and pbc, so the model sees periodic images.
crystal_batch = Batch.from_data_list([AtomicData.from_atoms(c, device=device) for c in crystals])

# 2. MACE-MPA-0 (the medium MPA-0 foundation model) through Toolkit's built-in wrapper.
#    enable_cueq=True swaps MACE's tensor products for NVIDIA's cuEquivariance GPU kernels.
#    dtype=torch.float32 matches the crystals' precision. Weights are frozen (train=False, the default);
#    forces still come from autograd on the positions.
mace_model = MACEWrapper.from_checkpoint(
    "medium-mpa-0",
    device=device,
    dtype=torch.float32,
    enable_cueq=True,
)

# 3. MACE has a cutoff, so it needs a neighbor list; build it once before this single call.
#    The hook uses each crystal's cell, so neighbors across the periodic boundary are included.
for hook in mace_model.make_neighbor_hooks():
    hook(HookContext(batch=crystal_batch, model=mace_model), DynamicsStage.BEFORE_COMPUTE)

# 4. One model call on all crystals; forces are one row per atom, eV/Å.
forces = mace_model(crystal_batch)["forces"].detach()

# 5. Largest force on any atom of each crystal: the per-atom force norm, reduced per crystal with
#    batch_idx (which crystal each atom belongs to), all on the GPU.
force_norm = forces.norm(dim=1)
start_max_force = torch.zeros(crystal_batch.num_graphs, device=device, dtype=force_norm.dtype)
start_max_force = start_max_force.scatter_reduce(0, crystal_batch.batch_idx.long(), force_norm,
                                                 reduce="amax", include_self=False)

print(f"crystal_batch: {crystal_batch.num_graphs} crystals, {crystal_batch.num_nodes:,} atoms on {crystal_batch.device}")
print(f"start_max_force: {tuple(start_max_force.shape)} eV/Å on {start_max_force.device}; "
      f"smallest {start_max_force.min().item():.3f}, median {start_max_force.median().item():.3f}, "
      f"largest {start_max_force.max().item():.3f} eV/Å")
