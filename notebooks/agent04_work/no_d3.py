# Leave one term out: AIMNet2 with electrostatics and no D3, on the same scans
import torch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.hooks import HookContext
from nvalchemi.models.pipeline import PipelineGroup, PipelineModelWrapper, PipelineStep

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. The same AIMNet2 -> Coulomb group as in composed_model, and nothing else: AIMNet2's predicted
#    charges are wired into the Coulomb term, and the forces come from the gradient of the summed energy.
no_d3_model = PipelineModelWrapper(groups=[
    PipelineGroup(steps=[PipelineStep(aimnet_model, wire={"charges": "partial_charges"}),
                         helpers.DirectCoulombAdapter(cutoff=15.0).to(device)],
                  use_autograd=True),
])

# 2. The same 90 structures, on a copy of scan_batch with this model's own neighbor list.
no_d3_batch = scan_batch.clone()
for hook in no_d3_model.make_neighbor_hooks():
    hook(HookContext(batch=no_d3_batch, model=no_d3_model), DynamicsStage.BEFORE_COMPUTE)

# 3. One call for all 90 structures.
no_d3_energy = no_d3_model(no_d3_batch)["energy"].detach()   # (90, 1) eV

print(f"no_d3_energy: {tuple(no_d3_energy.shape)} eV on {no_d3_energy.device}; "
      f"D3's share of the composed energy: {(composed_energy - no_d3_energy).min().item():.3f} to "
      f"{(composed_energy - no_d3_energy).max().item():.3f} eV per structure")
