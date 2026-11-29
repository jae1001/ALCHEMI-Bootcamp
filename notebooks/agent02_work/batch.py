# Five coffee molecules in one Batch: water, caffeine, sucrose, lactose, trigonelline
import torch
from ase import Atoms
from rdkit import Chem
from rdkit.Chem import AllChem
from nvalchemi.data import AtomicData, Batch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def molecule_from_smiles(name, smiles, seed=7):
    """One neutral gas-phase molecule as ASE Atoms: RDKit 3D embedding (fixed seed), then MMFF94 cleanup.
    The same recipe as the course loader, so caffeine and the others are built alike."""
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    if AllChem.EmbedMolecule(mol, randomSeed=seed) != 0:
        raise RuntimeError(f"RDKit could not build a 3D structure for {name}")
    AllChem.MMFFOptimizeMolecule(mol, maxIters=2000)
    atoms = Atoms([a.GetSymbol() for a in mol.GetAtoms()],
                  positions=mol.GetConformer().GetPositions(), pbc=False)
    atoms.info["name"] = name
    atoms.info["charge"] = Chem.GetFormalCharge(mol)  # 0 for all five; trigonelline is a zwitterion
    return atoms


# Coffee molecules not in the course loader, as isomeric SMILES
COFFEE_SMILES = {
    "water": "O",
    "sucrose": "OC[C@H]1O[C@@](CO)(O[C@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O)[C@@H](O)[C@@H]1O",
    "lactose": "OC[C@H]1O[C@@H](O[C@@H]2[C@@H](CO)O[C@@H](O)[C@H](O)[C@H]2O)[C@H](O)[C@@H](O)[C@H]1O",  # beta-lactose
    "trigonelline": "C[n+]1cccc(c1)C([O-])=O",  # N-methylpyridinium-3-carboxylate, net charge 0
}

names = ["water", "caffeine", "sucrose", "lactose", "trigonelline"]  # batch order, as asked
molecule_atoms = []
for name in names:
    if name == "caffeine":
        atoms = helpers.load_molecule("caffeine")  # the lesson's caffeine
        atoms.info["charge"] = 0
    else:
        atoms = molecule_from_smiles(name, COFFEE_SMILES[name])
        print(f"built {name}: {atoms.get_chemical_formula()}, {len(atoms)} atoms, from its SMILES with RDKit")
    molecule_atoms.append(atoms)

# ASE Atoms -> AtomicData, each built directly on the GPU
molecule_data = [AtomicData.from_atoms(atoms, device=device) for atoms in molecule_atoms]

# Pack the five into one Batch: atoms stacked into shared tensors, batch_idx records each atom's molecule
batch = Batch.from_data_list(molecule_data, device=device)

print(f"batch: {batch.num_graphs} molecules, {batch.num_nodes} atom rows, "
      f"atoms per molecule {batch.num_nodes_per_graph.tolist()}, on {batch.device}")
