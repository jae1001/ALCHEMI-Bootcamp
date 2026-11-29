# A vacancy hop in copper: one periodic NEB path of 107-atom fcc copper with MACE-MPA-0
from pathlib import Path

import pandas as pd
import torch
from nvalchemi.data import AtomicData, Batch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.dynamics.mep import NEB, ClimbingImageConfig, interpolate_paths
from nvalchemi.hooks import HookContext
from nvalchemi.models.mace import MACEWrapper

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. The two ends: fcc copper, 3x3x3 cell, one vacancy, 107 atoms, periodic, fixed cell; in the product one
#    neighbour of the vacancy has moved into it. Same atoms in the same order at both ends.
hop_reactant, hop_product = helpers.load_copper_vacancy_hop()
for atoms in (hop_reactant, hop_product):
    atoms.info.setdefault("charge", 0)
initial = Batch.from_data_list([AtomicData.from_atoms(hop_reactant, device=device)])
final = Batch.from_data_list([AtomicData.from_atoms(hop_product, device=device)])

# 2. MACE-MPA-0 through Toolkit's built-in wrapper, float32, with cuEquivariance (the model of "Ready-made").
mace_model = MACEWrapper.from_checkpoint("medium-mpa-0", device=device, dtype=torch.float32, enable_cueq=True)

# 3. The first path: a straight line of num_images images; for a periodic cell interpolate_paths takes the
#    minimum-image displacement, so the hopping atom moves the short way. The cell is the same on every image.
hop_path = interpolate_paths(initial, final, num_images=neb_settings["num_images"])
hop_path["energy"] = torch.zeros(hop_path.num_graphs, 1, dtype=hop_path.positions.dtype, device=device)
hop_path["forces"] = torch.zeros_like(hop_path.positions)
hop_path["velocities"] = torch.zeros_like(hop_path.positions)

# 4. One climbing-image NEB call with neb_settings, as for the molecules, with its diagnostics log.
hop_log = Path("agent08_work") / "hop_neb_log.csv"
neb = NEB(model=mace_model, fmax=neb_settings["fmax"], n_steps=neb_settings["n_steps"],
          climbing=ClimbingImageConfig(mode="after_regular", regular_fmax=neb_settings["regular_fmax"]),
          diagnostics_log_path=hop_log, diagnostics_frequency=1)
print(f"NEB: 1 periodic path, {hop_path.num_graphs} images of {hop_reactant.get_chemical_formula()} "
      f"({len(hop_reactant)} atoms), MACE-MPA-0")
hop_path = neb.run(hop_path)

# 5. The energy of every image at its final positions (one model call), kept on the path for the plot,
#    and the forward barrier: highest interior image minus the reactant end, eV.
for hook in mace_model.make_neighbor_hooks():
    hook(HookContext(batch=hop_path, model=mace_model), DynamicsStage.BEFORE_COMPUTE)
hop_energy = mace_model(hop_path)["energy"].detach()
hop_path["energy"] = hop_energy
e = hop_energy.reshape(-1)
hop_barrier = (e[1:-1].max() - e[0]).reshape(1)                       # (1,) eV
top_image = int(torch.argmax(e[1:-1])) + 1

# 6. Converged or only stopped: the last force in the log against fmax, and the first step it was finished.
log = pd.read_csv(hop_log).sort_values("step")
last_fmax = float(log["fmax"].iloc[-1])
finished = log[log["fmax"] <= neb_settings["fmax"]]
stop_step = int(finished["step"].iloc[0]) if len(finished) else None
print(f"vacancy hop: barrier {hop_barrier.item():.4f} eV at image {top_image}; last fmax {last_fmax:.4f} eV/Å, "
      + (f"converged, first finished at step {stop_step}" if last_fmax <= neb_settings["fmax"] else "NOT converged"))
