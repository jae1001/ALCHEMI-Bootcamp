# Run it in stages, the ordinary way: one group runs NVT until every trajectory has passed its rule or
# reached the step cap, then NVE for the whole group, then the next group starts. No fused stages, no refill.
import torch
from nvalchemi.data import Batch
from nvalchemi.dynamics import DynamicsStage

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class PassedOnce:
    """In a plain engine every trajectory keeps running NVT until the whole group is done, so its window
    mean can drift back out of the tolerance after it has passed. This keeps a pass: once a trajectory's
    gap has been within the tolerance, its gap stays 0, so the group stops when every trajectory has passed
    once (or at the step cap), the rule the fused stages apply per trajectory."""
    stage = DynamicsStage.AFTER_STEP
    frequency = 1

    def __init__(self):
        self.passed = torch.zeros(len(trajectories), dtype=torch.bool, device=device)

    def __call__(self, ctx, stage):
        n = ctx.batch.num_graphs
        ids = ctx.batch.simulation_id.reshape(-1)[:n].long()
        gap = ctx.batch.temperature_gap.reshape(-1)[:n]
        self.passed[ids] |= gap <= stage_settings["tolerance"]
        ctx.batch["temperature_gap"] = torch.where(self.passed[ids], torch.zeros_like(gap), gap).reshape(-1, 1)


class StepCount:
    """Counts the steps an engine takes (a Python counter, no read from the GPU)."""
    stage = DynamicsStage.AFTER_STEP
    frequency = 1

    def __init__(self):
        self.steps = 0

    def __call__(self, ctx, stage):
        self.steps += 1


# The same groups as the fused run: simulation_id order, each within max_batch_size and max_atoms.
ordered = sorted(trajectories, key=lambda d: int(d.simulation_id.reshape(-1)[0]))
staged_groups, current, atoms = [], [], 0
for data in ordered:
    if current and (len(current) == max_batch_size or atoms + data.num_nodes > max_atoms):
        staged_groups.append(current); current, atoms = [], 0
    current.append(data); atoms += data.num_nodes
staged_groups.append(current)

staged_batches = []
with helpers.time_route(device) as timer:   # the building of the batches included, as for the other routes
    for k, group in enumerate(staged_groups, 1):
        batch = Batch.from_data_list(group).to(device)
        batch["temperature_gap"] = torch.full((batch.num_graphs, 1), float("inf"), device=device)
        nvt, nve = build_stages()              # the same stages, rule and lengths as the other routes
        nvt.register_hook(PassedOnce())        # after build_stages' TemperatureWindow, before the rule is checked
        nvt_count, nve_count = StepCount(), StepCount()
        nvt.register_hook(nvt_count)
        nve.register_hook(nve_count)
        for engine in (nvt, nve):
            for hook in composed_model.make_neighbor_hooks():
                engine.register_hook(hook)
        with nvt:
            batch = nvt.run(batch)             # plain engine: the whole group, until all passed or the cap
        with nve:
            batch = nve.run(batch)             # then NVE for the whole group, nve_steps
        staged_batches.append(batch)
        print(f"  group {k}/{len(staged_groups)}: {batch.num_graphs} trajectories, {batch.num_nodes} atoms; "
              f"NVT {nvt_count.steps} steps, NVE {nve_count.steps} steps")
staged_seconds = timer.elapsed_s
print(f"staged: {len(staged_batches)} groups, {sum(b.num_graphs for b in staged_batches)} trajectories in "
      f"{staged_seconds:.1f} s")
