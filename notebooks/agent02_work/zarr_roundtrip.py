# Save the coffee batch with its energies and forces to a Zarr store, then read it back
from pathlib import Path

import torch
from nvalchemi.data.datapipes import AtomicDataZarrReader, AtomicDataZarrWriter, DataLoader, Dataset

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Attach the model's results to the batch, so the store keeps structures and results together:
#    energy is one row per molecule (5, 1), forces one row per atom (134, 3).
batch["energy"] = energy
batch["forces"] = forces

# 2. A new store in agent02_work/. write() refuses to overwrite an existing store, so a rerun
#    takes the next free name (coffee_results.zarr, coffee_results_2.zarr, ...) and deletes nothing.
store_path = Path("agent02_work") / "coffee_results.zarr"
n = 2
while store_path.exists():
    store_path = Path("agent02_work") / f"coffee_results_{n}.zarr"
    n += 1

# 3. Write the whole batch in one go: each field becomes one Zarr array, with the same name and shape.
AtomicDataZarrWriter(str(store_path)).write(batch)
print(f"saved {batch.num_graphs} structures, {batch.num_nodes} atoms to {store_path}")

# 4. Read it back the way a later workflow would: reader -> Dataset (on the GPU) -> DataLoader.
#    One batch of all structures, in the stored order (no shuffling).
reader = AtomicDataZarrReader(str(store_path))
dataset = Dataset(reader, device=device)
loader = DataLoader(dataset, batch_size=len(dataset), shuffle=False)
loaded_batch = next(iter(loader))

print(f"read back {loaded_batch.num_graphs} structures, {loaded_batch.num_nodes} atoms on {loaded_batch.device}")
