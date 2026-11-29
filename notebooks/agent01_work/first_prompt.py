# Energy of one molecule with AIMNet2 (single point, no relaxation)
import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.hooks import HookContext
from nvalchemi.models.aimnet2 import AIMNet2Wrapper

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {device}")

# 1. The molecule, at the geometry the loader returns (no relaxation).
#    AIMNet2 covers H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I; caffeine is C, H, N, O.
my_molecule = helpers.load_caffeine()  # ASE Atoms; atoms.info["charge"] = 0

# 2. ASE Atoms -> AtomicData (reads the total charge from atoms.info) -> a batch of one.
data = AtomicData.from_atoms(my_molecule, device=device)
batch = Batch.from_data_list([data]).to(device)

# 3. Pretrained AIMNet2 (wB97M-D3 checkpoint), float32, on the GPU.
#    As Toolkit ships it, the wrapper leaves out the Coulomb and D3 dispersion terms.
model = AIMNet2Wrapper.from_checkpoint("aimnet2", device=device)
model.eval()

# 4. AIMNet2 reads a neighbor matrix from the batch. Outside a dynamics run,
#    call the model's neighbor-list hook once to build it.
for hook in model.make_neighbor_hooks():
    hook(HookContext(batch=batch, model=model), DynamicsStage.BEFORE_COMPUTE)

# 5. One forward pass. Forces come from autograd, so no torch.no_grad() here.
outputs = model(batch)
my_energy = outputs["energy"].detach()  # shape [1, 1], eV, stays on the GPU

print(f"AIMNet2 energy: {my_energy.item():.4f} eV  ({len(my_molecule)} atoms, on {my_energy.device})")
