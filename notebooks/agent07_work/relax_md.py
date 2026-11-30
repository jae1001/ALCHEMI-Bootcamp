# Relax, then MD: each trajectory relaxes with FIRE2 and enters MD as soon as its own relaxation has
# converged, in fused stages, one batch at a time within the capacity
import torch
from nvalchemi.data import Batch
from nvalchemi.dynamics import FIRE2, ConvergenceHook, DynamicsStage, FusedStage, NVTLangevin

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
relax_fmax = 0.05        # eV/Å: a structure is relaxed when its largest force is at or below this
relax_steps_cap = 500    # FIRE2 step cap per trajectory
md_steps = 200           # MD length per trajectory: NVT Langevin at the study's temperature, dt and friction
s = stage_settings
n_total = len(trajectories)

# Steps every trajectory takes in each stage, by simulation_id; they give relax_md_trace.
relax_md_steps = torch.zeros(2, n_total, dtype=torch.long, device=device)


class StageCounter:
    """Count the steps of every trajectory in one stage (its own steps, not the batch's)."""
    stage = DynamicsStage.AFTER_STEP
    frequency = 1

    def __init__(self, which):
        self.which = which

    def __call__(self, ctx, stage):
        n = ctx.batch.num_graphs
        ids = ctx.batch.simulation_id.reshape(-1)[:n].long()
        active = ctx.active_graph_mask
        relax_md_steps[self.which].index_add_(0, ids, torch.ones_like(ids) if active is None else active.long())


def build_relax_md():
    """A fresh (relax, md) pair: FIRE2 with its own force rule and cap, then MD of a fixed length."""
    relax = FIRE2(model=composed_model, dt=0.1, n_steps=relax_steps_cap,
                  convergence_hook=ConvergenceHook.from_fmax(relax_fmax), device_type=device.type)
    relax.register_hook(StageCounter(0))
    md = NVTLangevin(model=composed_model, dt=s["dt"], temperature=s["temperature"], friction=s["friction"],
                     random_seed=0, n_steps=md_steps, device_type=device.type)
    md.register_hook(StageCounter(1))
    return relax, md


# Batches in simulation_id order within max_batch_size and max_atoms, as in the other routes.
ordered = sorted(trajectories, key=lambda d: int(d.simulation_id.reshape(-1)[0]))
relax_md_groups, current, atoms = [], [], 0
for data in ordered:
    if current and (len(current) == max_batch_size or atoms + data.num_nodes > max_atoms):
        relax_md_groups.append(current); current, atoms = [], 0
    current.append(data); atoms += data.num_nodes
relax_md_groups.append(current)

relax_md_batches = []
for k, group in enumerate(relax_md_groups, 1):
    batch = Batch.from_data_list(group).to(device)
    relax, md = build_relax_md()
    fused = relax + md                                  # FusedStage: each trajectory at its own stage
    for hook in composed_model.make_neighbor_hooks():
        fused.register_hook(hook)
    with fused:
        relax_md_batches.append(fused.run(batch, n_steps=relax_steps_cap + md_steps + 1))
    print(f"  batch {k}/{len(relax_md_groups)}: {batch.num_graphs} trajectories, {batch.num_nodes} atoms done")

# relax_md_trace, in simulation_id order: the step of the move to MD and the step of the finish, both
# counted from the trajectory's own first step.
relax_md_trace = torch.stack([relax_md_steps[0], relax_md_steps[0] + relax_md_steps[1]], dim=1).cpu()
print(f"relax, then MD: {n_total} trajectories in {len(relax_md_batches)} batches; moved to MD after "
      f"{int(relax_md_trace[:, 0].min())} to {int(relax_md_trace[:, 0].max())} steps, "
      f"{int((relax_md_trace[:, 0] >= relax_steps_cap).sum())} at the relaxation step cap")
