# Fuse NVT and NVE: every trajectory runs NVT at 300 K until its temperature has settled, then NVE for a
# fixed length, in one batch where each trajectory is at its own stage
import torch
from nvalchemi.data import Batch
from nvalchemi.dynamics import KB_EV, NVE, ConvergenceHook, DynamicsStage, FusedStage, NVTLangevin

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
s = stage_settings
n_total = len(trajectories)


def graph_temperature(batch):
    """Kinetic temperature of every graph, T = 2 KE / (3 N kB), K, (n_graphs,)."""
    ke = 0.5 * batch.atomic_masses * (batch.velocities ** 2).sum(dim=1)
    ke_graph = torch.zeros(batch.num_graphs, device=ke.device, dtype=ke.dtype).index_add_(0, batch.batch_idx.long(), ke)
    return 2.0 * ke_graph / (3.0 * batch.num_nodes_per_graph.to(ke.dtype) * KB_EV)


class TemperatureWindow:
    """NVT's stopping rule, kept per trajectory by simulation_id: after each NVT step, store the
    trajectory's temperature in its own ring of the last `window` steps, and write to the batch field
    `temperature_gap` how far the mean of that ring is from the target (inf until the ring is full)."""
    stage = DynamicsStage.AFTER_STEP
    frequency = 1

    def __init__(self):
        self.ring = torch.zeros(n_total, s["window"], device=device)
        self.count = torch.zeros(n_total, dtype=torch.long, device=device)

    def __call__(self, ctx, stage):
        batch = ctx.batch
        n = batch.num_graphs
        ids = batch.simulation_id.reshape(-1)[:n].long()
        active = ctx.active_graph_mask if ctx.active_graph_mask is not None else torch.ones(n, dtype=torch.bool, device=device)
        slot = self.count[ids] % s["window"]
        current = self.ring[ids, slot]
        self.ring[ids, slot] = torch.where(active, graph_temperature(batch), current)
        self.count[ids] += active.long()
        gap = (self.ring[ids].mean(dim=1) - s["temperature"]).abs()
        gap = torch.where(self.count[ids] >= s["window"], gap, torch.full_like(gap, float("inf")))
        batch["temperature_gap"] = gap.reshape(-1, 1)


# Steps every trajectory takes in each stage, by simulation_id; they give stage_trace.
stage_steps = torch.zeros(2, n_total, dtype=torch.long, device=device)


class StageSteps:
    """Count the MD steps of every trajectory in one stage (its own steps, not the batch's)."""
    stage = DynamicsStage.AFTER_STEP
    frequency = 1

    def __init__(self, which):
        self.which = which

    def __call__(self, ctx, stage):
        n = ctx.batch.num_graphs
        ids = ctx.batch.simulation_id.reshape(-1)[:n].long()
        active = ctx.active_graph_mask
        stage_steps[self.which].index_add_(0, ids, torch.ones_like(ids) if active is None else active.long())


def build_stages():
    """A fresh (nvt, nve) pair. NVT stops a trajectory once the mean temperature over its last `window`
    steps is within `tolerance` of the target, or at its step cap; NVE then runs a fixed length."""
    nvt = NVTLangevin(model=composed_model, dt=s["dt"], temperature=s["temperature"], friction=s["friction"],
                      random_seed=0, n_steps=s["nvt_steps"],
                      convergence_hook=ConvergenceHook(criteria=[{"key": "temperature_gap", "threshold": s["tolerance"]}]),
                      device_type=device.type)
    nvt.register_hook(TemperatureWindow())   # fills temperature_gap before the rule is checked
    nvt.register_hook(StageSteps(0))
    nve = NVE(model=composed_model, dt=s["dt"], n_steps=s["nve_steps"], device_type=device.type)
    nve.register_hook(StageSteps(1))
    return nvt, nve


class Progress:
    """Every 100 steps, how many trajectories of the batch are in NVT, in NVE and finished."""
    stage = DynamicsStage.AFTER_STEP
    frequency = 100

    def __call__(self, ctx, stage):
        st = ctx.batch.status.view(-1)[:ctx.batch.num_graphs]
        print(f"    step {ctx.step_count}: NVT {int((st == 0).sum())}, NVE {int((st == 1).sum())}, done {int((st >= 2).sum())}")


# Batches of trajectories in simulation_id order, each within max_batch_size and max_atoms.
ordered = sorted(trajectories, key=lambda d: int(d.simulation_id.reshape(-1)[0]))
groups, current, atoms = [], [], 0
for data in ordered:
    if current and (len(current) == max_batch_size or atoms + data.num_nodes > max_atoms):
        groups.append(current); current, atoms = [], 0
    current.append(data); atoms += data.num_nodes
groups.append(current)

# The run, timed with the course timer around all of it, the building of its batches included.
stage_steps.zero_()
fused_batches = []
with helpers.time_route(device) as timer:
    for k, group in enumerate(groups, 1):
        batch = Batch.from_data_list(group).to(device)
        batch["temperature_gap"] = torch.full((batch.num_graphs, 1), float("inf"), device=device)
        nvt, nve = build_stages()
        fused = FusedStage(sub_stages=[(0, nvt), (1, nve)], device_type=device.type)
        for hook in composed_model.make_neighbor_hooks():
            fused.register_hook(hook)
        fused.register_hook(Progress())
        print(f"  batch {k}/{len(groups)}: {batch.num_graphs} trajectories, {batch.num_nodes} atoms")
        with fused:
            fused_batches.append(fused.run(batch, n_steps=s["nvt_steps"] + s["nve_steps"] + 1))
fused_seconds = timer.elapsed_s

# stage_trace, in simulation_id order: the step of the move to NVE and the step of the finish, both
# counted from the trajectory's own first step.
stage_trace = torch.stack([stage_steps[0], stage_steps[0] + stage_steps[1]], dim=1).cpu()
print(f"fused: {n_total} trajectories in {len(fused_batches)} batches, {fused_seconds:.1f} s; "
      f"move to NVE after {int(stage_trace[:, 0].min())} to {int(stage_trace[:, 0].max())} steps, "
      f"{int((stage_trace[:, 0] >= s['nvt_steps']).sum())} at the NVT step cap")
