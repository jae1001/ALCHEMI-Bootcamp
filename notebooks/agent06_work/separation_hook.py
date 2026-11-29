# Record your own quantity: the plain run again (same start, same seed), now with a hook that records
# two distances per complex every 10 steps: the centre-of-mass separation of its two fragments and
# the nearest contact between them
import torch
from nvalchemi.data import Batch
from nvalchemi.dynamics import DynamicsStage, NVTLangevin

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
record_every = 10   # the same steps as the interaction energy: 0, 10, ..., 990

# 1. The same start as the plain run: the three complexes at rest.
distance_batch = Batch.from_data_list(complexes).to(device)
n_complexes = distance_batch.num_graphs

# 2. Fixed index tensors, built once: which complex each atom is in, which fragment it is in, and every
#    (atom of A, atom of B) pair of each complex. The hook then works with tensor operations only.
complex_of_atom = distance_batch.batch_idx.long()
starts = torch.cumsum(distance_batch.num_nodes_per_graph, 0) - distance_batch.num_nodes_per_graph
in_a = torch.zeros(distance_batch.num_nodes, dtype=torch.bool, device=device)
pair_a, pair_b, pair_complex = [], [], []
for k, (start, n, n_a) in enumerate(zip(starts.tolist(), distance_batch.num_nodes_per_graph.tolist(), fragment_a_sizes)):
    in_a[start:start + n_a] = True
    a = torch.arange(start, start + n_a, device=device)
    b = torch.arange(start + n_a, start + n, device=device)
    pair_a.append(a.repeat_interleave(len(b))); pair_b.append(b.repeat(len(a)))
    pair_complex.append(torch.full((len(a) * len(b),), k, device=device))
pair_a, pair_b, pair_complex = torch.cat(pair_a), torch.cat(pair_b), torch.cat(pair_complex)
masses = distance_batch.atomic_masses.reshape(-1, 1)
fragment_of_atom = complex_of_atom * 2 + (~in_a).long()   # 0: A of complex 0, 1: B of complex 0, 2: A of complex 1, ...


def fragment_distances(positions):
    """(separation, nearest contact) of each complex in Å, both (n_complexes,)."""
    weighted = torch.zeros(2 * n_complexes, 3, device=device).index_add_(0, fragment_of_atom, masses * positions)
    mass = torch.zeros(2 * n_complexes, 1, device=device).index_add_(0, fragment_of_atom, masses)
    com = weighted / mass                                            # centre of mass of each fragment
    separation = (com[0::2] - com[1::2]).norm(dim=1)
    pair_distance = (positions[pair_a] - positions[pair_b]).norm(dim=1)
    nearest = torch.full((n_complexes,), float("inf"), device=device).scatter_reduce(
        0, pair_complex, pair_distance, reduce="amin")
    return separation, nearest


class DistanceRecorder:
    """Every 10 steps, record both distances of every complex; rows stay on the GPU during the run."""
    stage = DynamicsStage.AFTER_STEP
    frequency = record_every

    def __init__(self):
        self.steps, self.separation, self.nearest = [], [], []

    def __call__(self, ctx, stage):
        sep, near = fragment_distances(ctx.batch.positions.detach())
        self.steps.append(ctx.step_count)
        self.separation.append(sep)
        self.nearest.append(near)
        if ctx.step_count % 200 == 0:
            print(f"  step {ctx.step_count}/{run_settings['n_steps']}")


start_separation, start_nearest = fragment_distances(distance_batch.positions)

# 3. The plain run again, with run_settings and the same seed, and the distance hook.
md = NVTLangevin(model=composed_model, dt=run_settings["dt"], temperature=run_settings["temperature"],
                 friction=run_settings["friction"], random_seed=run_settings["seed"],
                 n_steps=run_settings["n_steps"], device_type=device.type)
for hook in composed_model.make_neighbor_hooks():
    md.register_hook(hook)
distance_recorder = DistanceRecorder()
md.register_hook(distance_recorder)

print(f"NVT Langevin again: {n_complexes} complexes, {run_settings['n_steps']} steps, seed {run_settings['seed']}; "
      f"distances every {record_every} steps")
with md:
    distance_batch = md.run(distance_batch)

# 4. The outputs, on the same saved steps as the interaction energy.
separation = torch.stack(distance_recorder.separation)        # (n_saved, 3) Å
nearest_contact = torch.stack(distance_recorder.nearest)      # (n_saved, 3) Å
assert distance_recorder.steps == saved_step.tolist(), "the distances must be recorded on the same steps"
print(f"separation {tuple(separation.shape)} Å, nearest_contact {tuple(nearest_contact.shape)} Å on {separation.device}")
print("at the start, separation: " + ", ".join(f"{v:.2f}" for v in start_separation.tolist())
      + " Å; nearest contact: " + ", ".join(f"{v:.2f}" for v in start_nearest.tolist()) + " Å")
