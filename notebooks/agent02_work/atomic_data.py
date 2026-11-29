# One structure as AtomicData: caffeine from an xyz file, via ASE, on the GPU
import torch
from ase.io import read
from nvalchemi.data import AtomicData

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. The xyz file as an ASE Atoms object (CPU, NumPy arrays).
#    format="xyz" reads it as plain xyz: the comment line is a description, not key=value data.
caffeine_atoms = read("data/agent02/caffeine.xyz", format="xyz")

# 2. An xyz file holds no total charge; caffeine is neutral, so say so.
#    from_atoms reads it from atoms.info["charge"] (must be an integer).
caffeine_atoms.info["charge"] = 0

# 3. ASE Atoms -> AtomicData: named tensors, built directly on the GPU.
#    Without device=..., from_atoms creates them on the CPU.
caffeine_data = AtomicData.from_atoms(caffeine_atoms, device=device)

print(f"caffeine: {caffeine_atoms.get_chemical_formula()}, {caffeine_data.num_nodes} atoms, "
      f"positions {tuple(caffeine_data.positions.shape)} on {caffeine_data.positions.device}")
