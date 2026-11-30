# One out, one in: the same NVT -> NVE study with refill. A finished trajectory goes to the store and a
# waiting one takes its place, so the active batch stays full until the waiting list is empty
import torch
from nvalchemi.data import Batch
from nvalchemi.data.datapipes import InMemoryDataset
from nvalchemi.dynamics import DynamicsStage, FusedStage, SizeAwareSampler

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
refill_every = 10   # steps between refill checks
completed = helpers.CudaCompletionSink(capacity=len(trajectories), device=device)   # the course store


class RefillProgress:
    """Every 100 steps, how many trajectories are finished and how many are active."""
    stage = DynamicsStage.AFTER_STEP
    frequency = 100

    def __call__(self, ctx, stage):
        print(f"    step {ctx.step_count}: active {ctx.batch.num_graphs} trajectories ({ctx.batch.num_nodes} atoms), "
              f"finished {completed._count} of {len(trajectories)}")


# Timed like the fused route: the building of the waiting list included.
with helpers.time_route(device) as timer:
    # 1. The waiting list: every trajectory in one Batch, in simulation_id order, as an in-memory dataset.
    #    temperature_gap starts at inf for each, so the NVT rule cannot pass before its window is full.
    waiting_batch = Batch.from_data_list(sorted(trajectories, key=lambda d: int(d.simulation_id.reshape(-1)[0]))).to(device)
    waiting_batch["temperature_gap"] = torch.full((waiting_batch.num_graphs, 1), float("inf"), device=device)
    waiting = InMemoryDataset(waiting_batch, device=device)

    # 2. The sampler fills the first active batch up to the limits, then hands over a waiting trajectory
    #    that fits each place freed; finished trajectories go to the store.
    sampler = SizeAwareSampler(waiting, max_batch_size=max_batch_size, max_atoms=max_atoms)

    # 3. The same stages as the fused run (build_stages from step 1), in a FusedStage that refills.
    nvt, nve = build_stages()
    fused = FusedStage(sub_stages=[(0, nvt), (1, nve)], sampler=sampler, sinks=[completed],
                       refill_frequency=refill_every, device_type=device.type)
    for hook in composed_model.make_neighbor_hooks():
        fused.register_hook(hook)
    fused.register_hook(RefillProgress())
    with fused:
        fused.run(n_steps=50_000)   # batch=None: the sampler builds the batch; ends when every trajectory is done
inflight_seconds = timer.elapsed_s

finished = completed.read()
finished_ids = torch.cat([b.simulation_id.reshape(-1) for b in ([finished] if isinstance(finished, Batch) else finished)])
print(f"refill: {int(torch.unique(finished_ids).numel())} of {len(trajectories)} trajectories finished in "
      f"{inflight_seconds:.1f} s (fused without refill: {fused_seconds:.1f} s)")
