# Interaction energy during a run: three complexes at 1000 K, built-in hooks for frames and log,
# and a hook of our own that records E(AB) - E(A) - E(B) every 10 steps
from pathlib import Path

import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import DynamicsStage, NVTLangevin
from nvalchemi.dynamics.hooks import LoggingHook, SnapshotHook
from nvalchemi.dynamics.sinks import HostMemory
from nvalchemi.hooks import HookContext

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EV_TO_KCAL = 23.0605   # kcal/mol per eV
record_every = 10      # steps between records, for our hook and the built-in ones
n_complexes = len(complexes)

# 1. The three complexes (at rest, neutral) in one batch.
md_batch = Batch.from_data_list(complexes).to(device)

# 2. A batch for measuring interaction energies: the three complexes AB, then each complex's fragments
#    A and B as molecules of their own (every fragment is neutral). Atoms are in the same order as in
#    md_batch, so the live positions can be copied in as they are, once for the AB part and once for
#    the fragment part.
def molecule(data, sl=slice(None)):
    """Positions, atomic numbers and a total charge of 0 for the atoms `sl` of one complex."""
    return AtomicData(positions=data.positions[sl].clone(), atomic_numbers=data.atomic_numbers[sl].clone(),
                      charge=torch.zeros(1, 1, device=device))


fragments = [molecule(d, sl) for d, n_a in zip(complexes, fragment_a_sizes)
             for sl in (slice(0, n_a), slice(n_a, None))]
probe_batch = Batch.from_data_list([molecule(d) for d in complexes] + fragments).to(device)   # 3 AB + 6 fragments
probe_hooks = composed_model.make_neighbor_hooks()   # the probe's own neighbor lists


def interaction_kcal(positions):
    """E(AB) - E(A) - E(B) for each complex, kcal/mol, at the given positions of md_batch (n_complexes,)."""
    probe_batch["positions"] = torch.cat([positions, positions]).detach().clone()
    for hook in probe_hooks:
        hook(HookContext(batch=probe_batch, model=composed_model), DynamicsStage.BEFORE_COMPUTE)
    e = composed_model(probe_batch)["energy"].detach().reshape(-1)
    e_ab, e_a, e_b = e[:n_complexes], e[n_complexes::2], e[n_complexes + 1::2]
    return (e_ab - e_a - e_b) * EV_TO_KCAL


class InteractionRecorder:
    """Every 10 steps, record each complex's interaction energy; rows stay on the GPU during the run."""
    stage = DynamicsStage.AFTER_STEP
    frequency = record_every

    def __init__(self):
        self.steps, self.rows = [], []

    def __call__(self, ctx, stage):
        self.steps.append(ctx.step_count)
        self.rows.append(interaction_kcal(ctx.batch.positions))
        if ctx.step_count % 200 == 0:
            print(f"  step {ctx.step_count}/{run_settings['n_steps']}")


# 3. The value at the starting structure.
start_interaction_energy = interaction_kcal(md_batch.positions)   # (3,) kcal/mol

# 4. Langevin MD with run_settings, and three hooks: two built-in ones and ours.
md = NVTLangevin(model=composed_model, dt=run_settings["dt"], temperature=run_settings["temperature"],
                 friction=run_settings["friction"], random_seed=run_settings["seed"],
                 n_steps=run_settings["n_steps"], device_type=device.type)
for hook in composed_model.make_neighbor_hooks():   # neighbor lists rebuilt as the atoms move
    md.register_hook(hook)

plain_store = HostMemory(capacity=n_complexes * (run_settings["n_steps"] // record_every + 1))
md.register_hook(SnapshotHook(sink=plain_store, frequency=record_every))      # built-in: saved frames
plain_log = Path("agent06_work") / "plain_log.csv"
log_hook = LoggingHook(backend="csv", log_path=plain_log, frequency=record_every)   # built-in: one row per complex
md.register_hook(log_hook)
recorder = InteractionRecorder()
md.register_hook(recorder)                                                   # ours: interaction energy

print(f"NVT Langevin: {n_complexes} complexes, {run_settings['n_steps']} steps of {run_settings['dt']} fs "
      f"at {run_settings['temperature']} K; records every {record_every} steps")
with md:
    md_batch = md.run(md_batch)
log_hook.close()   # flush the CSV log

# 5. The outputs.
saved_step = torch.tensor(recorder.steps)                  # (n_saved,) MD steps
interaction_energy = torch.stack(recorder.rows)            # (n_saved, 3) kcal/mol, on the GPU
print(f"saved_step {tuple(saved_step.shape)}, steps {saved_step[0].item()} to {saved_step[-1].item()}; "
      f"interaction_energy {tuple(interaction_energy.shape)} kcal/mol on {interaction_energy.device}")
print("starting value, kcal/mol: " + ", ".join(f"{v:.2f}" for v in start_interaction_energy.tolist())
      + " | mean along the run: " + ", ".join(f"{v:.2f}" for v in interaction_energy.mean(dim=0).tolist()))
