# Add D3: AIMNet2 + D3(BJ) dispersion as two independent terms of one model
import torch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.hooks import HookContext
from nvalchemi.models.dftd3 import DFTD3ModelWrapper

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Toolkit's D3(BJ) dispersion term with the parameters that belong to this AIMNet2 checkpoint
#    (wB97M-D3: a1, a2, s8, a 15 Å cutoff and the reference C6 file).
d3_settings = helpers.d3_settings()
d3_term = DFTD3ModelWrapper(**d3_settings).to(device)
print("D3(BJ) settings:", {k: v for k, v in d3_settings.items() if k != "param_file"})

# 2. One model from two independent terms: `+` builds a PipelineModelWrapper that adds their
#    energies and forces. Neither term needs the other's output, so they simply sum.
d3_model = aimnet_model + d3_term

# 3. Neighbor lists from the composed model: it knows both cutoffs (AIMNet2's short one, D3's 15 Å)
#    and builds what each term needs. A copy of scan_batch, so scan_batch keeps its own lists.
d3_batch = scan_batch.clone()
for hook in d3_model.make_neighbor_hooks():
    hook(HookContext(batch=d3_batch, model=d3_model), DynamicsStage.BEFORE_COMPUTE)

# 4. One call for all 90 structures.
d3_energy = d3_model(d3_batch)["energy"].detach()   # (90, 1) eV

dispersion = (d3_energy - base_energy).view(-1)
print(f"d3_energy: {tuple(d3_energy.shape)} eV on {d3_energy.device}; "
      f"D3 adds {dispersion.min().item():.3f} to {dispersion.max().item():.3f} eV per structure")
