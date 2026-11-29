# The whole coffee model in one 3D view, read back from the Zarr store
import numpy as np
from ase import Atoms
from IPython.display import display
from helpers import viewers_three

names = ["water", "caffeine", "sucrose", "lactose", "trigonelline"]  # the batch order
numbers = loaded_batch.atomic_numbers.cpu().numpy()
positions = loaded_batch.positions.cpu().numpy()
counts = loaded_batch.num_nodes_per_graph.cpu().tolist()
energies = loaded_batch.energy.reshape(-1).cpu().numpy()
largest_force = [0.0] * len(counts)

# Lay the five molecules side by side along x, each centred, with a 2.5 Å gap between them,
# so they share one view without touching. Positions inside each molecule are unchanged.
scene_numbers, scene_positions = [], []
x_edge, start = 0.0, 0
for i, n in enumerate(counts):
    xyz = positions[start:start + n] - positions[start:start + n].mean(axis=0)
    width = xyz[:, 0].max() - xyz[:, 0].min()
    xyz[:, 0] += x_edge - xyz[:, 0].min()
    x_edge += width + 2.5
    scene_numbers.append(numbers[start:start + n])
    scene_positions.append(xyz)
    largest_force[i] = float(np.linalg.norm(loaded_batch.forces[start:start + n].cpu().numpy(), axis=1).max())
    start += n

coffee_scene = Atoms(numbers=np.concatenate(scene_numbers), positions=np.concatenate(scene_positions))
display(viewers_three.show_structure_three(coffee_scene))

print(f"coffee model from {store_path}: {coffee_scene.get_chemical_formula()}, {len(coffee_scene)} atoms; left to right:")
for name, n, e, f in zip(names, counts, energies, largest_force):
    print(f"  {name:13s} {n:3d} atoms   energy {e:11.3f} eV   largest force {f:.3f} eV/Å")
