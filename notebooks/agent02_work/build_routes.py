# One batch of n_structures coffee molecules, built three ways and timed
import time

import numpy as np
import pandas as pd
import torch
from nvalchemi.data import AtomicData, Batch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Setup, not timed: the structures and their coordinates exist before any build ---
# The five coffee molecules of the batch step (molecule_atoms: water, caffeine, sucrose,
# lactose, trigonelline) in turn, each copy rattled by 0.02 Å so no two copies are identical.
rng = np.random.default_rng(7)
coffee_structures = []
for i in range(n_structures):
    atoms = molecule_atoms[i % len(molecule_atoms)].copy()  # .copy() keeps info, including charge = 0
    atoms.positions += rng.normal(scale=0.02, size=atoms.positions.shape)
    coffee_structures.append(atoms)
n_atoms = sum(len(a) for a in coffee_structures)
print(f"{n_structures:,} coffee structures, {len(molecule_atoms)} molecules in turn, "
      f"{min(len(a) for a in coffee_structures)} to {max(len(a) for a in coffee_structures)} atoms each, "
      f"{n_atoms:,} atoms in all; every copy rattled by 0.02 Å")

# For the tensor route: positions and atomic numbers as plain CPU tensors, one dict per structure
raw_dicts = [
    {"positions": torch.as_tensor(a.positions, dtype=torch.float32),
     "atomic_numbers": torch.as_tensor(a.numbers, dtype=torch.int32)}  # the dtypes AtomicData uses
    for a in coffee_structures
]


# --- The three routes ---
def from_objects_cpu_then_move():
    """AtomicData per structure on the CPU, one Batch, one move of the whole batch to the GPU."""
    return Batch.from_data_list([AtomicData.from_atoms(a) for a in coffee_structures]).to(device)


def from_objects_direct_gpu():
    """AtomicData per structure built directly on the GPU: one small host-to-GPU copy per structure."""
    return Batch.from_data_list([AtomicData.from_atoms(a, device=device) for a in coffee_structures])


def from_tensors():
    """Raw tensor dicts straight into a Batch: no AtomicData objects, no validation."""
    return Batch.from_raw_dicts(raw_dicts, device=device)


def best_time(build, repeats=5):
    """Best wall time of `repeats` builds after one warm-up; synchronize so GPU copies are counted."""
    build()  # warm-up: first-call allocations and imports
    times = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        built = build()
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    assert built.num_graphs == n_structures and built.num_nodes == n_atoms
    return min(times)


routes = [
    ("from objects on the CPU, then moved to the GPU", "all AtomicData fields", from_objects_cpu_then_move),
    ("from objects directly on the GPU", "all AtomicData fields", from_objects_direct_gpu),
    ("from tensors", "positions atomic_numbers", from_tensors),
]
rows = []
for route, fields, build in routes:
    best = best_time(build)
    rows.append({"route": route, "fields": fields, "structures": n_structures, "atoms": n_atoms,
                 "runs": 5, "best time (ms)": round(1e3 * best, 2)})
    print(f"{route}: best of 5 = {1e3 * best:.1f} ms")

build_table = pd.DataFrame(rows)
build_table
