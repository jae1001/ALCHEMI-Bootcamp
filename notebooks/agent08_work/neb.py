# Relax every path with one climbing-image NEB call, then read each path's barrier and whether it converged
from pathlib import Path

import pandas as pd
import torch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.dynamics.mep import NEB, ClimbingImageConfig
from nvalchemi.hooks import HookContext

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. One NEB call for all three paths, with neb_settings: the band first relaxes as a regular NEB; once a
#    path's largest force is at or below regular_fmax, its highest image starts climbing to the top; the
#    path stops when its largest force is at or below fmax, or when the step budget runs out.
neb_log = Path("agent08_work") / "neb_log.csv"   # diagnostics: one row per path at every step
neb = NEB(
    model=model,
    fmax=neb_settings["fmax"],
    n_steps=neb_settings["n_steps"],
    climbing=ClimbingImageConfig(mode="after_regular", regular_fmax=neb_settings["regular_fmax"]),
    diagnostics_log_path=neb_log,
    diagnostics_frequency=1,
)
print(f"NEB: {paths.group_layout.num_groups} paths, {paths.num_graphs} images; climbing from "
      f"{neb_settings['regular_fmax']} eV/Å, stop at {neb_settings['fmax']} eV/Å, at most {neb_settings['n_steps']} steps")
relaxed_paths = neb.run(paths.clone())   # paths itself stays the straight-line start

# 2. The energy of every image at its final positions, from one model call, in the order of the batch (eV).
for hook in model.make_neighbor_hooks():
    hook(HookContext(batch=relaxed_paths, model=model), DynamicsStage.BEFORE_COMPUTE)
path_energy = model(relaxed_paths)["energy"].detach().reshape(-1)        # (24,) eV

# 3. Forward barrier of each path: its highest interior image minus its reactant end (first image), eV.
#    (The log's energy_barrier counts from the lower end, which is not always the reactant.)
images = relaxed_paths.group_layout.num_graphs_per_group.tolist()
barriers, start = [], 0
for n in images:
    e = path_energy[start:start + n]
    barriers.append((e[1:-1].max() - e[0]).item())
    start += n
barriers = torch.tensor(barriers)                                        # (3,) eV

# 4. Converged or only stopped: a path counts as converged when its last logged force is at or below fmax.
log = pd.read_csv(neb_log)
last = log.sort_values("step").groupby("group_idx").tail(1).sort_values("group_idx")
converged = torch.tensor((last["fmax"] <= neb_settings["fmax"]).to_numpy())   # (3,) True / False

for name, b, ok, f, s in zip(reaction_names, barriers.tolist(), converged.tolist(), last["fmax"], last["step"]):
    print(f"  {name}: barrier {b:.4f} eV ({b * 23.0605:.2f} kcal/mol), last fmax {f:.4f} eV/Å at step {int(s)}, "
          f"{'converged' if ok else 'NOT converged'}")
