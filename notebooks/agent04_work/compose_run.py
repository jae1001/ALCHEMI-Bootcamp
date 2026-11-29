# Add electrostatics: AIMNet2 charges feed a Coulomb term, D3 stays an independent term
import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.hooks import HookContext
from nvalchemi.models.pipeline import PipelineGroup, PipelineModelWrapper, PipelineStep

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. The Coulomb term: finite 1/r electrostatics between atomic partial charges, over 15 Å
#    (every atom pair of these molecules, the same range as D3).
coulomb_term = helpers.DirectCoulombAdapter(cutoff=15.0).to(device)

# 2. The composed model, the D3 model with electrostatics added:
#    - group 1: AIMNet2, then Coulomb. AIMNet2 predicts a charge on every atom; the wire renames its
#      "charges" output to "partial_charges", the input the Coulomb term reads. use_autograd=True takes
#      the forces of this group from the gradient of its summed energy, so they include how the
#      charges themselves change with the positions and stay consistent with the energy.
#    - group 2: D3, the same term as in d3_model; it needs nothing from the others, so it is summed.
composed_model = PipelineModelWrapper(groups=[
    PipelineGroup(steps=[PipelineStep(aimnet_model, wire={"charges": "partial_charges"}), coulomb_term],
                  use_autograd=True),
    PipelineGroup(steps=[d3_term]),
])


def evaluate(batch):
    """Neighbor lists from the composed model, then one call; energy (n_structures, 1) eV."""
    for hook in composed_model.make_neighbor_hooks():
        hook(HookContext(batch=batch, model=composed_model), DynamicsStage.BEFORE_COMPUTE)
    return composed_model(batch)["energy"].detach()


# 3. The three scans: a copy of scan_batch, 90 structures.
composed_energy = evaluate(scan_batch.clone())                                  # (90, 1) eV

# 4. The NCIA pairs: 205 complexes as AB, A, B, 615 structures, charges kept, loader's order.
ncia_structures = helpers.load_ncia()
ncia_batch = Batch.from_data_list([AtomicData.from_atoms(s, device=device) for s in ncia_structures])
ncia_energy = evaluate(ncia_batch)                                              # (615, 1) eV

print(f"composed_energy: {tuple(composed_energy.shape)} eV; ncia_energy: {tuple(ncia_energy.shape)} eV "
      f"({ncia_batch.num_nodes:,} atoms), both on {ncia_energy.device}")
