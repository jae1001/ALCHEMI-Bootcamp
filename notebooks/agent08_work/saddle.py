# Saddle point or not: test every image of the relaxed paths with the model's forces and its Hessian
import pandas as pd
import torch
from nvalchemi.dynamics import DynamicsStage
from nvalchemi.hooks import HookContext

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
force_limit = 0.005        # eV/Å: a saddle point has (almost) no force on any atom
imaginary_cutoff = 20.0    # cm^-1: a mode counts as imaginary below -20 cm^-1 (smaller values are numerical noise)
TO_WAVENUMBER = 521.471    # sqrt(eV / (Å^2 amu)) -> cm^-1

# 1. A separate analysis copy of the relaxed paths with its own neighbor data; relaxed_paths stays as it is.
analysis = relaxed_paths.clone()
for hook in model.make_neighbor_hooks():
    hook(HookContext(batch=analysis, model=model), DynamicsStage.BEFORE_COMPUTE)

# 2. Stationarity: the model's own forces at every image (not the NEB forces), largest per image.
forces = model(analysis)["forces"].detach()
force_norm = forces.norm(dim=1)
largest_force = torch.zeros(analysis.num_graphs, device=device, dtype=force_norm.dtype).scatter_reduce(
    0, analysis.batch_idx.long(), force_norm, reduce="amax", include_self=False)

# 3. Curvature: the dense Hessian of every image in one call, written to analysis["hessian"],
#    packed as [sum of N_i^2, 3, 3] with axes [atom_out, atom_in, xyz_out, xyz_in] for each image in turn.
model.compute_hessian(analysis)
hessian = analysis.hessian.detach().double()


def imaginary_modes(H, positions, masses):
    """Count the imaginary modes of one image: mass-weight the Hessian, project out the three rigid
    translations and three rotations about the centre of mass, and count frequencies below -cutoff."""
    n = positions.shape[0]
    m = masses.double().repeat_interleave(3)                       # (3N,)
    Hmw = H / torch.sqrt(m[:, None] * m[None, :])                  # mass-weighted, eV / (Å^2 amu)
    x = positions.double() - (masses.double()[:, None] * positions.double()).sum(0) / masses.double().sum()
    sqrt_m = torch.sqrt(masses.double())[:, None]
    rigid = []
    for axis in range(3):                                          # translations
        t = torch.zeros(n, 3, dtype=torch.float64, device=H.device); t[:, axis] = 1.0
        rigid.append((t * sqrt_m).reshape(-1))
    for axis in torch.eye(3, dtype=torch.float64, device=H.device):   # rotations: axis x r
        rigid.append((torch.cross(axis.expand(n, 3), x, dim=1) * sqrt_m).reshape(-1))
    Q, _ = torch.linalg.qr(torch.stack(rigid, dim=1))              # orthonormal rigid-body basis
    P = torch.eye(3 * n, dtype=torch.float64, device=H.device) - Q @ Q.T
    eigenvalues = torch.linalg.eigvalsh(P @ Hmw @ P)
    frequencies = torch.sign(eigenvalues) * torch.sqrt(eigenvalues.abs()) * TO_WAVENUMBER   # cm^-1, negative = imaginary
    return int((frequencies < -imaginary_cutoff).sum()), frequencies.min().item()


# 4. One row per image: path, image number within the path, largest force, imaginary modes, yes or no.
counts = analysis.num_nodes_per_graph.tolist()
images_per_path = analysis.group_layout.num_graphs_per_group.tolist()
path_of_image = [name for name, n in zip(reaction_names, images_per_path) for _ in range(n)]
image_in_path = [k for n in images_per_path for k in range(n)]
rows, atom_start, h_start = [], 0, 0
for g, n in enumerate(counts):
    H = hessian[h_start:h_start + n * n].reshape(n, n, 3, 3).permute(0, 2, 1, 3).reshape(3 * n, 3 * n)
    H = 0.5 * (H + H.T)                                            # symmetrize float32 round-off
    n_imag, lowest = imaginary_modes(H, analysis.positions[atom_start:atom_start + n].detach(),
                                     analysis.atomic_masses[atom_start:atom_start + n])
    f = largest_force[g].item()
    rows.append({"path": path_of_image[g], "image": image_in_path[g], "largest_force_eV_per_A": round(f, 4),
                 "imaginary_modes": n_imag, "lowest_frequency_cm-1": round(lowest, 1),
                 "saddle": "yes" if (f <= force_limit and n_imag == 1) else "no"})
    atom_start += n
    h_start += n * n

saddle_table = pd.DataFrame(rows)
print("saddle points (largest force <= 0.005 eV/Å and exactly one imaginary mode):")
for name in reaction_names:
    hits = saddle_table[(saddle_table.path == name) & (saddle_table.saddle == "yes")]
    print(f"  {name}: images {hits.image.tolist()}")
saddle_table
