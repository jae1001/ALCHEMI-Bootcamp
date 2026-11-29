# Freeze atoms with a hook: the plain run again with fragment A of each complex held in place
import torch
from nvalchemi._typing import AtomCategory
from nvalchemi.data import Batch
from nvalchemi.dynamics import NVTLangevin
from nvalchemi.dynamics.hooks import FreezeAtomsHook, SnapshotHook
from nvalchemi.dynamics.sinks import HostMemory

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
record_every = 10   # save a frame every 10 steps, as in the plain run

# 1. The same start as the plain run, and a mask of the atoms to freeze: the first fragment_a_sizes[i]
#    atoms of complex i (fragment A), one entry per atom of the batch.
frozen_batch = Batch.from_data_list(complexes).to(device)
starts = (torch.cumsum(frozen_batch.num_nodes_per_graph, 0) - frozen_batch.num_nodes_per_graph).tolist()
frozen_mask = torch.zeros(frozen_batch.num_nodes, dtype=torch.bool, device=device)
for start, n_a in zip(starts, fragment_a_sizes):
    frozen_mask[start:start + n_a] = True

# 2. Mark those atoms for Toolkit's FreezeAtomsHook: it freezes atoms whose atom_categories is SPECIAL.
categories = frozen_batch.atom_categories.clone()
categories[frozen_mask] = AtomCategory.SPECIAL.value
frozen_batch["atom_categories"] = categories

# 3. The plain run's settings and seed, with the built-in freeze hook and frames saved as before.
md = NVTLangevin(model=composed_model, dt=run_settings["dt"], temperature=run_settings["temperature"],
                 friction=run_settings["friction"], random_seed=run_settings["seed"],
                 n_steps=run_settings["n_steps"], device_type=device.type)
for hook in composed_model.make_neighbor_hooks():
    md.register_hook(hook)
md.register_hook(FreezeAtomsHook())   # every step: restore frozen positions, clear their velocities and forces
frozen_store = HostMemory(capacity=frozen_batch.num_graphs * (run_settings["n_steps"] // record_every + 1))
md.register_hook(SnapshotHook(sink=frozen_store, frequency=record_every))

start_positions = frozen_batch.positions.clone()
print(f"NVT Langevin with {int(frozen_mask.sum())} of {frozen_batch.num_nodes} atoms frozen (fragment A of each "
      f"complex), {run_settings['n_steps']} steps, seed {run_settings['seed']}")
with md:
    frozen_batch = md.run(frozen_batch)

moved = (frozen_batch.positions - start_positions).norm(dim=1)
print(f"after the run: frozen atoms moved at most {moved[frozen_mask].max().item():.4f} Å, "
      f"free atoms at most {moved[~frozen_mask].max().item():.2f} Å from the start")
