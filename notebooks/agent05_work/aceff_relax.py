# Relax a batch of small molecules with the guest model, the way the crystals were relaxed in "Ready-made"
import time

import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import LBFGS, ConvergenceHook, FusedStage

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

force_threshold = 0.05   # eV/Å: a molecule is relaxed when the largest force on any atom is at or below this
max_steps = 500          # per-molecule step budget

# 1. The molecules (ethanol, acetate, aspirin, paracetamol, caffeine) in one batch, total charges kept
#    from atoms.info (acetate is -1), on the GPU.
molecules = helpers.load_small_molecules()
molecule_batch = Batch.from_data_list([AtomicData.from_atoms(m, device=device) for m in molecules])

# 2. The same relaxation as for the crystals: L-BFGS inside a FusedStage, each molecule stopping as soon as
#    its largest force falls below the threshold. The guest model is used exactly like a built-in one.
opt = LBFGS(model=aceff_model, n_steps=max_steps,
            convergence_hook=ConvergenceHook.from_fmax(force_threshold), device_type=device.type)
fused = FusedStage(sub_stages=[(0, opt)], device_type=device.type)
for hook in aceff_model.make_neighbor_hooks():   # none: AceFF builds its own neighbor list
    fused.register_hook(hook)

start = time.perf_counter()
with fused:
    relaxed_batch = fused.run(molecule_batch.clone(), n_steps=max_steps + 1)   # molecule_batch stays at the start
if device.type == "cuda":
    torch.cuda.synchronize()

# 3. Largest force on any atom of each molecule, from the forces of the final step, (n_molecules,) eV/Å.
force_norm = relaxed_batch.forces.norm(dim=1)
relaxed_max_force = torch.zeros(relaxed_batch.num_graphs, device=device, dtype=force_norm.dtype).scatter_reduce(
    0, relaxed_batch.batch_idx.long(), force_norm, reduce="amax", include_self=False)

names = [m.info.get("name", m.get_chemical_formula()) for m in molecules]
print(f"relaxed {relaxed_batch.num_graphs} molecules ({relaxed_batch.num_nodes} atoms) in "
      f"{time.perf_counter() - start:.1f} s; {int((relaxed_max_force <= force_threshold).sum())} of "
      f"{relaxed_batch.num_graphs} at or below {force_threshold} eV/Å")
print("largest force, eV/Å: " + ", ".join(f"{n} {f:.4f}" for n, f in zip(names, relaxed_max_force.tolist())))
