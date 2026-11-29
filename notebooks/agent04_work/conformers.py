# Find the lowest conformer: relax all alanine dipeptide starts at once with the composed model
import time

import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import FIRE2, ConvergenceHook, DynamicsStage, FusedStage
from nvalchemi.hooks import HookContext

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

fmax = helpers.relax_settings()["fmax"]   # eV/Å: a conformer is relaxed when its largest force is below this
max_steps = 2000                          # per-conformer step budget
EV_TO_KCAL = 23.0605                      # kcal/mol per eV

# 1. The starts: 139 conformers on a grid of the backbone angles phi and psi, neutral (charge 0 in
#    atoms.info), in the loader's order, as one batch on the GPU.
grid = helpers.load_dipeptide_grid()
conformer_batch = Batch.from_data_list([AtomicData.from_atoms(a, device=device) for a in grid])


class Progress:
    """Every 200 steps, print how many conformers are still relaxing (one host read per 200 steps)."""
    stage = DynamicsStage.AFTER_STEP
    frequency = 200

    def __call__(self, ctx, stage):
        active = int((ctx.batch.status.view(-1) < 1).sum())
        print(f"  step {ctx.step_count}: {active} of {ctx.batch.num_graphs} conformers still relaxing")


# 2. One FIRE2 relaxation of the whole batch with the composed model (AIMNet2 + Coulomb + D3), inside a
#    FusedStage so each conformer stops as soon as its largest force falls below fmax.
opt = FIRE2(model=composed_model, dt=0.1, n_steps=max_steps,
            convergence_hook=ConvergenceHook.from_fmax(fmax), device_type=device.type)
fused = FusedStage(sub_stages=[(0, opt)], device_type=device.type)
for hook in composed_model.make_neighbor_hooks():   # neighbor lists rebuilt as the atoms move
    fused.register_hook(hook)
fused.register_hook(Progress())

print(f"relaxing {conformer_batch.num_graphs} conformers ({conformer_batch.num_nodes:,} atoms) "
      f"to fmax {fmax} eV/Å, at most {max_steps} steps each")
start = time.perf_counter()
with fused:
    relaxed_conformers = fused.run(conformer_batch.clone(), n_steps=max_steps + 1)   # starts kept as they were
if device.type == "cuda":
    torch.cuda.synchronize()
print(f"done in {time.perf_counter() - start:.1f} s")

# 3. The energy of every relaxed conformer from one more call at its final positions, in the loader's order.
for hook in composed_model.make_neighbor_hooks():
    hook(HookContext(batch=relaxed_conformers, model=composed_model), DynamicsStage.BEFORE_COMPUTE)
final = composed_model(relaxed_conformers)
conformer_energy = final["energy"].detach().view(-1)          # (139,) eV

# 4. Did every conformer converge, and how do they rank?
force_norm = final["forces"].detach().norm(dim=1)
max_force = torch.zeros(relaxed_conformers.num_graphs, device=device, dtype=force_norm.dtype).scatter_reduce(
    0, relaxed_conformers.batch_idx.long(), force_norm, reduce="amax", include_self=False)
relative = (conformer_energy - conformer_energy.min()) * EV_TO_KCAL
order = torch.argsort(conformer_energy)
print(f"{int((max_force <= fmax).sum())} of {relaxed_conformers.num_graphs} conformers below fmax "
      f"(largest remaining force {max_force.max().item():.4f} eV/Å)")
print(f"relative energies span 0 to {relative.max().item():.2f} kcal/mol; lowest five (index: kcal/mol): "
      + ", ".join(f"{i}: {relative[i].item():.2f}" for i in order[:5].tolist()))
