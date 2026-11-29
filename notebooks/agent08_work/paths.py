# Build the paths: every reaction's straight-line chain of images in one Batch
import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics.mep import interpolate_paths

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. The two ends of every reaction as two batches, graph i of each being reaction i. The loader has
#    already matched the atoms by index and laid the ends over each other, so no alignment here
#    (remove_translation_and_rotation stays False). Each end keeps its total charge from atoms.info
#    (0 when the loader sets none: all three reactions are neutral).
for atoms in (*reactants, *products):
    atoms.info.setdefault("charge", 0)
initial = Batch.from_data_list([AtomicData.from_atoms(a, device=device) for a in reactants])
final = Batch.from_data_list([AtomicData.from_atoms(a, device=device) for a in products])

# 2. One straight line of num_images images per reaction, both ends included, all in one Batch with one
#    group of images per path.
paths = interpolate_paths(initial, final, num_images=neb_settings["num_images"])

# 3. interpolate_paths returns positions, atoms and charges only; the NEB run reads energy, forces and
#    velocities too, so attach them, empty, with the shapes it expects.
paths["energy"] = torch.zeros(paths.num_graphs, 1, dtype=paths.positions.dtype, device=device)
paths["forces"] = torch.zeros_like(paths.positions)
paths["velocities"] = torch.zeros_like(paths.positions)

layout = paths.group_layout
print(f"paths: {layout.num_groups} paths, {paths.num_graphs} images in one Batch on {paths.device}; "
      f"images per path {layout.num_graphs_per_group.tolist()}")
