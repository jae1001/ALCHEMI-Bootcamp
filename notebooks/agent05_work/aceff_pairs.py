# The guest beside the composed model: AceFF 2.0 on the 90 pair-scan structures in one batch
import torch
from nvalchemi.data import AtomicData, Batch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. All 90 structures of the three pair scans (each point as AB, A and B) in one batch, in the
#    loader's order; from_atoms keeps each structure's total charge (0 or -1) from atoms.info.
scan_batch = Batch.from_data_list([AtomicData.from_atoms(s, device=device) for s in scan_structures])

# 2. One call of the wrapped model, as for a built-in one. AceFF builds its own neighbor list, so no
#    neighbor hooks are needed; forces come back too, but this step uses the energies.
aceff_energy = aceff_model(scan_batch)["energy"].detach()   # (90, 1) eV

charges = scan_batch.charge.view(-1)
print(f"scan_batch: {scan_batch.num_graphs} structures, {scan_batch.num_nodes:,} atoms on {scan_batch.device}; "
      f"total charge 0: {int((charges == 0).sum())}, -1: {int((charges == -1).sum())}")
print(f"aceff_energy: {tuple(aceff_energy.shape)} eV on {aceff_energy.device}")
