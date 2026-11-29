# One AIMNet2 call on the coffee batch: an energy per molecule, a force per atom
import torch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.hooks import HookContext
from nvalchemi.models.aimnet2 import AIMNet2Wrapper

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
batch = batch.to(device)  # the five coffee molecules: water, caffeine, sucrose, lactose, trigonelline

# 1. Pretrained AIMNet2 (wB97M-D3 checkpoint) through Toolkit's built-in wrapper, float32, on the GPU.
#    As Toolkit ships it, the wrapper leaves out the Coulomb and D3 dispersion terms.
#    AIMNet2 covers H, B, C, N, O, F, Si, P, S, Cl, As, Se, Br, I; the batch has only H, C, N, O.
aimnet_model = AIMNet2Wrapper.from_checkpoint("aimnet2", device=device)
aimnet_model.eval()

# 2. AIMNet2 has a cutoff, so it reads a neighbor matrix from the batch. A simulation rebuilds it
#    every step; before a single call, run the model's neighbor-list hook once to build it.
for hook in aimnet_model.make_neighbor_hooks():
    hook(HookContext(batch=batch, model=aimnet_model), DynamicsStage.BEFORE_COMPUTE)

# 3. One forward pass for all five molecules. Forces come from autograd (the gradient of the
#    energy), so no torch.no_grad() here. The charge of each molecule (0) is read from the batch.
outputs = aimnet_model(batch)
energy = outputs["energy"].detach()  # (structures, 1), eV
forces = outputs["forces"].detach()  # (atoms, 3), eV/Å

print(f"energy {tuple(energy.shape)} on {energy.device}, forces {tuple(forces.shape)} on {forces.device}")
