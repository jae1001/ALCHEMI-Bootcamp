# AIMNet2 as it comes: every structure of the three pair scans in one batch, one model call
import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.hooks import HookContext
from nvalchemi.models.aimnet2 import AIMNet2Wrapper

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 0. Which terms the built-in wrapper leaves out: AIMNet2 itself has three parts, a short-range
#    learned energy, a Coulomb term between its predicted atomic charges, and D3 dispersion.
#    Toolkit's AIMNet2Wrapper keeps only the learned part; it switches off Coulomb and D3 on purpose,
#    so that they can be added back as separate models (the next steps of this lesson).
print("AIMNet2Wrapper as it comes: learned short-range energy only; Coulomb and D3 dispersion are left out")

# 1. All 90 structures (each pair AB and its molecules A and B, at ten separations) in one batch,
#    in the loader's order. from_atoms reads each structure's total charge (0 or -1) from atoms.info.
scan_batch = Batch.from_data_list([AtomicData.from_atoms(s, device=device) for s in scan_structures])

# 2. AIMNet2 (wB97M-D3 checkpoint) through Toolkit's built-in wrapper, as it comes, float32, on the GPU.
#    The scans hold only H, C, N and O, all covered by AIMNet2.
aimnet_model = AIMNet2Wrapper.from_checkpoint("aimnet2", device=device)
aimnet_model.eval()

# 3. AIMNet2 has a cutoff: build the neighbor list once before this single call.
for hook in aimnet_model.make_neighbor_hooks():
    hook(HookContext(batch=scan_batch, model=aimnet_model), DynamicsStage.BEFORE_COMPUTE)

# 4. One call for all 90 structures; forces come from autograd, so no torch.no_grad().
base_energy = aimnet_model(scan_batch)["energy"].detach()   # (90, 1) eV, one row per structure

charges = scan_batch.charge.view(-1)
print(f"scan_batch: {scan_batch.num_graphs} structures, {scan_batch.num_nodes:,} atoms on {scan_batch.device}; "
      f"total charge 0: {int((charges == 0).sum())}, -1: {int((charges == -1).sum())}")
print(f"base_energy: {tuple(base_energy.shape)} eV on {base_energy.device}")
