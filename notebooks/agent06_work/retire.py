# Retire a complex past a distance limit: the plain run again, and a hook that stops a complex once its
# nearest contact goes above the limit while the others run on
import torch
from nvalchemi.data import Batch
from nvalchemi.dynamics import DynamicsStage, NVTLangevin
from nvalchemi.dynamics.hooks import SnapshotHook
from nvalchemi.dynamics.sinks import HostMemory

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
record_every = 10

# The limit, read off the section 2 plot: the largest nearest contacts were 3.36, 3.76 and 3.09 Å, so
# 3.5 Å is passed by propyne - methyl azide alone.
distance_limit = 3.5   # Å

# 1. The same start as the plain run (at rest, same seed), with a status column: 0 = running.
#    A plain engine stops moving a system whose status reaches its exit status (1).
retire_batch = Batch.from_data_list(complexes).to(device)
retire_batch["status"] = torch.zeros(retire_batch.num_graphs, 1, dtype=torch.long, device=device)
assert retire_batch.num_nodes == distance_batch.num_nodes   # same atoms, so fragment_distances (section 2) applies


class RetireByContact:
    """Every 10 steps, retire each running complex whose nearest contact is above the limit, and keep the
    step it was retired at. Tensor operations only: no Python decision on a GPU value in the loop."""
    stage = DynamicsStage.AFTER_STEP
    frequency = record_every

    def __init__(self, limit, n_systems):
        self.limit = limit
        self.stop_step = torch.full((n_systems,), -1, dtype=torch.long, device=device)   # -1: still running

    def __call__(self, ctx, stage):
        _, nearest = fragment_distances(ctx.batch.positions.detach())   # the section 2 measurement
        status = ctx.batch.status.view(-1)[:ctx.batch.num_graphs]
        running = status < ctx.workflow.exit_status
        retire = running & (nearest > self.limit)
        if ctx.active_graph_mask is not None:
            retire = retire & ctx.active_graph_mask
        status.copy_(torch.where(retire, torch.full_like(status, ctx.workflow.exit_status), status))
        self.stop_step.copy_(torch.where(retire, torch.full_like(self.stop_step, ctx.step_count), self.stop_step))


# 2. The plain run's settings and seed, the retiring hook, and frames saved every 10 steps.
md = NVTLangevin(model=composed_model, dt=run_settings["dt"], temperature=run_settings["temperature"],
                 friction=run_settings["friction"], random_seed=run_settings["seed"],
                 n_steps=run_settings["n_steps"], device_type=device.type)
for hook in composed_model.make_neighbor_hooks():
    md.register_hook(hook)
retire_hook = RetireByContact(distance_limit, retire_batch.num_graphs)
md.register_hook(retire_hook)
retire_store = HostMemory(capacity=retire_batch.num_graphs * (run_settings["n_steps"] // record_every + 1))
md.register_hook(SnapshotHook(sink=retire_store, frequency=record_every))

print(f"NVT Langevin, {run_settings['n_steps']} steps, seed {run_settings['seed']}; a complex retires once its "
      f"nearest contact is above {distance_limit} Å")
with md:
    retire_batch = md.run(retire_batch)

# 3. The outputs: the step each complex was retired at (-1 if it ran to the end) and its final status.
stop_step = retire_hook.stop_step                     # (3,) MD steps
final_status = retire_batch.status.view(-1).clone()   # (3,): 1 = retired, 0 = ran to the end
print("stop_step:", stop_step.tolist(), "| final_status:", final_status.tolist())
