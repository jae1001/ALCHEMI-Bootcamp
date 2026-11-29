# Wrap AceFF 2.0 (TorchMD-Net, TensorNet v2) as a Toolkit model: energy in eV, forces in eV/Å, on the GPU
#
# What has to be converted between the two libraries:
#   - atomic numbers: Toolkit int32 -> TorchMD-Net int64 (z)
#   - positions: both in Å, float32; kept as the same tensor so forces can come from autograd
#   - which molecule each atom is in: Toolkit batch_idx (int32) -> TorchMD-Net batch (int64)
#   - total charge: Toolkit charge (n_molecules, 1) -> TorchMD-Net q, one value per molecule (n_molecules,)
#   - neighbors: TorchMD-Net builds its own neighbor list inside the model, so the wrapper asks Toolkit
#     for none (neighbor_config=None) and needs no neighbor hooks
#   - energy: TorchMD-Net returns (n_molecules, 1) in eV (its ASE calculator passes it on unchanged,
#     and ASE works in eV); Toolkit expects the same [B, 1], so only the name and shape are checked
#   - forces: TorchMD-Net is loaded without its own derivative; the wrapper takes -dE/dx with autograd,
#     in eV/Å, one row per atom
# License: AceFF 2.0 code and weights are Apache 2.0 (model card, Acellera/AceFF-2.0 on Hugging Face).
import torch
from huggingface_hub import hf_hub_download
from torch import nn
from torchmdnet.models.model import load_model
from nvalchemi.models.base import BaseModelMixin, ModelConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class AceFFWrapper(nn.Module, BaseModelMixin):   # nn.Module first
    """AceFF 2.0 for Toolkit: small organic molecules (H, B, C, N, O, F, Si, P, S, Cl, Br, I),
    total charge -2 to +2, trained on molecules of up to 30 atoms; isolated molecules only (no PBC)."""

    def __init__(self, repo_id: str = "Acellera/AceFF-2.0", filename: str = "aceff_v2.0.ckpt",
                 max_num_neighbors: int = 64):
        super().__init__()
        # every __init__ argument kept under the same name, so Toolkit can rebuild the wrapper
        self.repo_id, self.filename, self.max_num_neighbors = repo_id, filename, max_num_neighbors

        # The checkpoint (12 MB) comes from the Hugging Face Hub on first use, then from the local cache.
        checkpoint = hf_hub_download(repo_id, filename)
        # derivative=False: TorchMD-Net returns the energy only; forces come from autograd in forward().
        # remove_ref_energy=True: add back the per-element reference energies, as its ASE calculator does.
        self.model = load_model(checkpoint, derivative=False, remove_ref_energy=True,
                                max_num_neighbors=max_num_neighbors, static_shapes=False)
        self.model.eval()
        for p in self.model.parameters():   # pretrained weights stay fixed
            p.requires_grad_(False)

        self.model_config = ModelConfig(
            outputs=frozenset({"energy", "forces"}),
            active_outputs={"energy", "forces"},
            autograd_outputs=frozenset({"forces"}),   # forces = -dE/dpositions
            autograd_inputs=frozenset({"positions"}),
            required_inputs=frozenset(),
            optional_inputs=frozenset({"charge"}),    # total charge per molecule; 0 when not given
            supports_pbc=False,
            needs_pbc=False,
            neighbor_config=None,                     # TorchMD-Net builds its own neighbor list
        )

    @property
    def embedding_shapes(self) -> dict[str, tuple[int, ...]]:
        return {}   # no embeddings exposed

    def compute_embeddings(self, data, **kwargs):
        raise NotImplementedError("AceFFWrapper exposes no embeddings")

    def adapt_input(self, data, **kwargs):
        """Toolkit Batch -> TorchMD-Net inputs (z, pos, batch, q)."""
        inputs = super().adapt_input(data, **kwargs)   # turns on requires_grad for positions
        n_molecules = data.num_graphs
        charge = getattr(data, "charge", None)
        if charge is None:
            charge = torch.zeros(n_molecules, device=data.positions.device)
        return {
            "z": data.atomic_numbers.long(),
            "pos": data.positions,                     # the Toolkit tensor itself: autograd reaches it
            "batch": data.batch_idx.long(),
            "q": charge.reshape(-1).to(data.positions.dtype),
            "num_systems": n_molecules,
        }

    def forward(self, data, **kwargs):
        inputs = self.adapt_input(data, **kwargs)
        energy, _ = self.model(inputs["z"], inputs["pos"], batch=inputs["batch"], q=inputs["q"],
                               num_systems=inputs["num_systems"])          # (n_molecules, 1) eV
        result = {"energy": energy}
        if "forces" in self.model_config.active_outputs:
            result["forces"] = -torch.autograd.grad(energy.sum(), inputs["pos"],
                                                    create_graph=self.training)[0]   # (n_atoms, 3) eV/Å
        return self.adapt_output(result, data)

    def adapt_output(self, model_output, data):
        """TorchMD-Net outputs -> Toolkit's output dict, energy as [B, 1]."""
        output = super().adapt_output(model_output, data)
        output["energy"] = model_output["energy"].reshape(-1, 1)
        if "forces" in self.model_config.active_outputs:
            output["forces"] = model_output["forces"]
        return output


aceff_model = AceFFWrapper().to(device)
print(f"aceff_model: AceFF 2.0 ({aceff_model.repo_id}) on {next(aceff_model.parameters()).device}; "
      f"outputs {sorted(aceff_model.model_config.active_outputs)}; neighbor hooks needed: "
      f"{len(aceff_model.make_neighbor_hooks())}")
