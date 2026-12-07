# Reproducing the pemion trimer workflow on ruby (2 × RTX A6000)

This guide covers rebuilding the environment and re-running the pemion trimer workflow (`SDAPP/pemion-trimer.ipynb` and the
scripts in `SDAPP/pemion_work/`) on a local Linux workstation with two NVIDIA RTX A6000 GPUs.

The original runs used Brev instance `g7e.2xlarge`: one RTX PRO 6000 Blackwell (96 GB), 8 vCPUs and driver 595.112.07.
Every timing below was measured there. **None has been measured on an A6000.** Run the timing tests in section 6 before
planning long jobs.

All energies are labelled `sPPB_type_research_trimer; AIMNet2+Coulomb+D3, provisional (no quantum reference)`. The
exceptions are the three DFT-checked pairs in notebook step 9.

---

## 1. Prerequisites on ruby

| Item | Requirement | Check |
|---|---|---|
| OS | Linux x86_64 | `uname -m` |
| GPUs | 2 × RTX A6000 (Ampere, compute capability 8.6, 48 GB each) | `nvidia-smi -L` |
| NVIDIA driver | new enough for **CUDA 13** wheels (torch `cu130`, `cupy-cuda13x`, `gpu4pyscf-cuda13x`): the "CUDA Version" in `nvidia-smi` must read 13.0 or higher (R580-series driver or newer) | `nvidia-smi` (top right) |
| uv | any recent version | `uv --version`; install: `curl -LsSf https://astral.sh/uv/install.sh \| sh` |
| git | with push access to the fork `jae1001/ALCHEMI-Bootcamp` | `git --version` |
| Disk | about 10 GB for the ALCHEMI runtime and caches, under 1 GB for the QM environment, about 200 MB for search outputs, plus 0.14–0.6 GB per DFT checkpoint (`qm/*.chk`; 5.3 GB for all of them) | `df -h` |

No system CUDA toolkit is needed. The wheels bring their own CUDA runtime, and the managed Python includes the headers
that Torch needs when it first compiles CUDA code.

If the driver is older than the CUDA 13 series, either update it, or rebuild the lock for a `cu12x` index. Rebuilding
changes the pinned environment, so record it if you do.

## 2. Get the code

```bash
git clone https://github.com/jae1001/ALCHEMI-Bootcamp.git
cd ALCHEMI-Bootcamp
git checkout coffee-tutorial-run
```

Every command below runs **from the repository root** unless a step says otherwise. `environment/runtime.env` expands
`${PWD}`, so the runtime caches land in `./.alchemi-runtime/` inside the clone. That layout differs from Brev, which uses
`/home/ubuntu/workspace/.alchemi-runtime/`; section 5 covers what that changes.

## 3. The ALCHEMI environment (search, analysis, notebook)

This follows the repository README ("Run the tutorials locally").

```bash
# exact packages from uv.lock: Python 3.12.13, torch 2.12.0+cu130, nvalchemi-toolkit 0.3.0, aimnet 0.2.0, RDKit, ...
uv sync --locked --managed-python --python 3.12.13 \
  --no-default-groups --group kernel --group lab
#   add  --group mcp  if an agent should drive JupyterLab (then start it with scripts/start-lab-mcp.sh)

# download and checksum-verify the model files (AIMNet2 wb97m-d3_0, D3 parameters, MACE)
uv run --locked --no-sync --env-file environment/runtime.env \
  python environment/prewarm_assets.py

# quick GPU check: one small Toolkit calculation on the assigned device
CUDA_VISIBLE_DEVICES=0 uv run --locked --no-sync --env-file environment/runtime.env \
  python environment/check_alchemi_cuda.py
CUDA_VISIBLE_DEVICES=1 uv run --locked --no-sync --env-file environment/runtime.env \
  python environment/check_alchemi_cuda.py
```

The pinned versions are recorded in `environment/runtime-pins.toml`: toolkit commits, model checksums, Python 3.12.13,
torch 2.12.0, CUDA index `cu130`.

### Notebook kernel

`pemion-trimer.ipynb` asks for a kernel named `alchemi-core`. Register the project interpreter under that name once:

```bash
uv run --locked --no-sync --env-file environment/runtime.env python -m ipykernel install --user \
  --name alchemi-core --display-name "Python 3 (ALCHEMI Core)"
```

Load `runtime.env` for this step too. It sets `JUPYTER_DATA_DIR` to `.alchemi-runtime/jupyter-data`, so a kernel
registered without it lands in `~/.local/share/jupyter` and is invisible to JupyterLab or `nbclient` started through
`runtime.env` (`NoSuchKernel: alchemi-core`; found on ruby, 7 Dec 2026). Check with
`uv run --locked --no-sync --env-file environment/runtime.env jupyter kernelspec list`.

Then start JupyterLab **through `runtime.env`**, so the kernels inherit `AIMNET_CACHE_DIR`, `ALCHEMI_D3_PARAM_FILE` and
the other cache paths:

```bash
uv run --locked --no-sync --env-file environment/runtime.env jupyter lab
```

Open `SDAPP/pemion-trimer.ipynb`. The notebook cells use paths relative to `SDAPP/` (for example `pemion_work/...`),
which is the notebook's own directory, so they work unchanged.

## 4. The QM environment (gpu4pyscf, for the DFT reference)

Keep this **separate** from the locked environment. It is not in `uv.lock`, and the gpu4pyscf and cupy dependencies
should not touch the ALCHEMI pins.

```bash
uv venv --python 3.12.13 ~/qm-venv            # same Python as the ALCHEMI environment
uv pip install --python ~/qm-venv/bin/python \
  gpu4pyscf-cuda13x==1.9.3 pyscf-dispersion rdkit "cupy-cuda13x[ctk]==14.2.0"
# versions used on Brev: gpu4pyscf 1.9.3, pyscf 2.15.1, cupy-cuda13x 14.2.0, gpu4pyscf-libxc-cuda13x 0.9.0
```

The `[ctk]` extra installs the CUDA libraries (cuBLAS, cuSOLVER, NVRTC, ...) as wheels. Brev had a system CUDA toolkit;
ruby has none, so without the extra the import fails with `ImportError: libcusolver.so.12`. On ruby (3 Dec 2026) the
extra pulled `cuda-toolkit` 13.5.0 wheels, which run under the 13.2 driver (595.99.02).

`cutensor` is optional. Without it gpu4pyscf prints "using cupy as the tensor contraction engine" and still works.

**Validate before any real run.** This takes about 30 s and checks three things: GPU and CPU agree, the GPU kernels run
on Ampere, and D3(BJ) is applied.

```bash
~/qm-venv/bin/python - <<'EOF'
from pyscf import gto, dft as cdft
from gpu4pyscf import dft as gdft
mol = gto.M(atom="O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587", basis="def2-tzvp", verbose=0)
for lab, mod in (("cpu", cdft), ("gpu", gdft)):
    mf = mod.RKS(mol, xc="wb97m-d3bj"); print(lab, f"{mf.kernel():.8f}", mf.scf_summary.get("dispersion"))
EOF
# expected on Brev: both -76.47290629, and a non-zero 'dispersion' entry
```

## 5. Paths to adapt

- **Python scripts in `SDAPP/pemion_work/`.** **Run them from that directory.** Most locate files from their own
  location, but `screen_contacts.py`, `decompose_energy.py` and `qm_pair_compare.py` use paths relative to the current
  directory.
  - **Load `runtime.env` from the repo root, not from `pemion_work`.** It expands `${PWD}`, so sourcing it elsewhere
    points the caches at the wrong place. On Brev this once started a second AIMNet2 download into `pemion_work/`.
  - The only path the code used to hard-code, the AIMNet2 checkpoint in `pemion_lib.py`, now follows `AIMNET_CACHE_DIR`
    (set by `runtime.env`). It falls back to the Brev path only when that variable is unset.
- **Shell watchers.** `after_*.sh`, `finalize_qm*.sh` and `run_qm_*.sh` are records of the Brev runs.
  - They contain `/home/ubuntu/workspace/...` paths, the Brev instance name, and a `brev stop` / `sudo shutdown`
    ending. **Do not run them on ruby as they are**: the fallback would shut the workstation down.
  - Copy the QM queue logic if you want it, but drop the stop step. Use `nohup` or `tmux` to keep jobs alive.
- **QM interpreter.** Commands below use `~/qm-venv/bin/python`. The Brev runs used `/home/ubuntu/workspace/.qm-venv`.

Set up each shell session like this; it's how the Brev runs were done:

```bash
REPO=~/ALCHEMI-Bootcamp                                 # adjust to the clone
cd "$REPO" && set -a && . environment/runtime.env && set +a   # ${PWD} = repo root -> caches in $REPO/.alchemi-runtime
cd "$REPO/SDAPP/pemion_work"
alc() { "$REPO/.venv/bin/python" "$@"; }                 # ALCHEMI environment (created by uv sync in section 3)
qm()  { ~/qm-venv/bin/python -W ignore "$@"; }           # QM environment
```

Every command in sections 6–8 runs from `SDAPP/pemion_work` in such a shell. A `tmux` session keeps both the shell and
the jobs alive.

## 6. Smoke and timing tests (do these first)

```bash
CUDA_VISIBLE_DEVICES=0 alc run_study.py --test       # tiny end-to-end search into production_test/
CUDA_VISIBLE_DEVICES=0 alc run_round2.py --test      # into production_round2_test/
CUDA_VISIBLE_DEVICES=0 alc run_bh.py --test          # one basin-hopping iteration into bh_test/
watch -n 2 nvidia-smi                                   # in another terminal: memory and utilisation
```

Reference numbers from the RTX PRO 6000 (96 GB):

| Job | Brev measurement |
|---|---|
| Basin-hopping iteration: 192 relaxations of the 380-atom trimer, batch 64 | 4–6.5 min |
| Round 2: 768 starts | 51 min |
| DFT def2-SVP single point (4,162 basis functions) | 15–19 min, 12 cycles, about 2 GB GPU |
| DFT def2-TZVP single point (8,502 basis functions) | 2–3 h; cycle 0 40–60 min, then 10–20 min per cycle; 5–8 cycles from an SVP start; 6–11 GB GPU |
| CH₃SO₃H dimer DFT (185–836 basis functions) | **faster on CPU**: 30 s – 33 min per SCF on 8 cores, about 7× faster than gpu4pyscf at this size |

Measured on ruby (RTX A6000, 3 Dec 2026):

| Job | ruby measurement |
|---|---|
| `run_study.py --test` / `run_round2.py --test` / `run_bh.py --test` | 207 s / 68 s / 56 s; peak 7.1 GB GPU memory |
| DFT def2-SVP single point (4,162 basis functions) | cycle 0 400 s, then 200–240 s per cycle: about 2.1× slower than Brev (FP64-bound) |

On 48 GB cards:
- **DFT fits easily.** The TZVP runs peaked at about 11 GB.
- **The trimer search batches** (64 molecules × 380 atoms) have not been measured on a 48 GB card. If `run_bh.py --test`
  runs out of memory, lower `batch_size` in `SETTINGS` (run_bh.py) or `S` (the other scripts), and record the change.
  Batch size changes only throughput, not the result of each relaxation.

## 7. Using both GPUs

Every script uses `device="cuda"`, which is the first **visible** GPU. Pick a card with `CUDA_VISIBLE_DEVICES`.
**None of the scripts splits one job across two GPUs.** To use both, run independent jobs side by side:

```bash
# two DFT single points at once, one per card (the main win: roughly halves a pair's wall time)
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 nohup ~/qm-venv/bin/python -W ignore qm_single_point.py --sdf bh/analysis/basins_lowest.sdf \
    --name mmmmmm_B0000 --tag mmmmmm_bh_B0000 --basis def2-svp > qm/gpu0.out 2>&1 &
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 nohup ~/qm-venv/bin/python -W ignore qm_single_point.py --sdf production_round2/analysis/basins_lowest.sdf \
    --name mmmmmm_B0000 --tag mmmmmm_r12_B0000 --basis def2-svp > qm/gpu1.out 2>&1 &
```

- **CPU threads.** `qm_single_point.py` calls `lib.num_threads(8)`, and gpu4pyscf uses the CPU for grids and initial
  guesses. With two jobs, make sure the cores aren't oversubscribed (check `nproc`). Lower the number in the script if
  ruby has fewer than about 16 cores.
- **Searches.** Run different rounds or isomers on different cards, each into its own `--out` directory. Watch out:
  - `run_bh.py` takes its random seed from `SETTINGS["seed"]` (37,000,000). **A second run with the same settings
    repeats the first exactly.** Change the seed, and record it, for an independent run.
  - `run_bh.py --iterations N` resumes from `state.npz`, so one run per output directory.
- **Stacking two jobs on one card** was not tested here. On Brev a single TZVP job kept the GPU at 100%, so expect
  little gain.

## 8. Reproducing the recorded results, in order

| Step | Command (from `SDAPP/pemion_work`) | Output | Notes |
|---|---|---|---|
| Build, pilot, potential | notebook cells 1–6 | `pemion_work/pilot/`, `structures/` | check that cell 4 reports the float64 shift fix |
| Round 1 search | `alc run_study.py` | `production/` | 2,448 starts; restartable by chunk |
| Round 1 basins | `alc analyse_minima.py` | `production/analysis/` | |
| Round 2 | `alc run_round2.py` then `alc analyse_minima.py --round2` | `production_round2/` | 768 starts |
| Basin hopping | `alc run_bh.py --iterations 24` then `alc analyse_minima.py --bh` | `bh/` | 64 chains × 3 isomers; resumable |
| Artefact screen | `alc screen_contacts.py` | `bh/analysis/contact_screen.csv` | |
| Screened basins | `alc analyse_minima.py [--round2 / --bh] --screened` | `*/analysis_screened/` | drops minima failing the current `chemical_state()` |
| AIMNet2 energy split | `alc decompose_energy.py` | `bh/analysis/energy_decomposition.csv` | |
| DFT pairs | `qm qm_single_point.py ...` (SVP first, then `--basis def2-tzvp --conv-tol 1e-6 --guess-chk qm/<tag>_def2-svp.chk`), then `qm qm_pair_compare.py` | `qm/` | see `run_qm_pairs3.sh` for the exact sequence and tags |
| CH₃SO₃H dimers | `alc msa_geoms.py`, then `OMP_NUM_THREADS=<cores> qm msa_dft.py` | `msa_diag/` | DFT on CPU; cached per SCF, so restartable |
| Notebook step 9 | run the step 9 cell, or `alc nb_update_step9.py` | notebook | |

**Expect small differences on ruby:**
- **GPU arithmetic** differs between Ampere and Blackwell. Relaxed energies agree to well within the 2 kJ/mol clustering
  prefilter, but individual relaxations can end in a different nearby minimum. Basin lists and "times found" counts
  will therefore not match exactly. The seeds are recorded, so the sampling itself is the same.
- **The new `chemical_state()` tests** (added 2 Dec 2026) reject fused-H and stretched C–H / O–H geometries during the
  searches. A rerun therefore accepts the screened set, not the original one. Compare against `*/analysis_screened/`,
  not `*/analysis/`.
- **DFT energies** should agree with `qm/*.json` to about 10⁻⁶ Eh (the convergence tolerance). Differences between pairs
  should agree to about 0.01 kJ/mol.

## 9. Lessons from the Brev runs (read before changing anything)

1. **Basin hopping finds holes in AIMNet2.** Examples are two non-bonded H atoms 0.29 Å apart, or C–H stretched to
   1.7 Å. One such geometry ranked lowest under AIMNet2 but lies 2,231 kJ/mol higher at DFT. `chemical_state()` now
   rejects:
   - non-bonded H···H < 1.4 Å;
   - C–H > 1.12 Å;
   - O–H > 1.05 Å.

   Each threshold lies in an empty gap of the 7,096 accepted minima.
2. **AIMNet2+Coulomb+D3 cannot rank the lowest conformers** of this molecule. Against ωB97M-D3(BJ)/def2-TZVP the
   pairwise errors were 4, 64 and 87 kJ/mol, with variable sign. Check any new "lowest" structure with DFT.
3. **def2-SVP is not a usable check** for H-bond-rich structures. It sat close to AIMNet2 and 58–72 kJ/mol away from
   TZVP. Use def2-TZVP or better. On CH₃SO₃H dimers, counterpoise-corrected TZVP was within 0.5 kJ/mol of QZVPP.
4. **gpu4pyscf on small molecules** (under about 1,000 basis functions) is slower than CPU PySCF. Use the CPU for
   fragments and the GPU for the 380-atom trimer.
5. **PySCF at `verbose=4` copies the running script into its log.** Don't parse the log with substring matches. Match
   whole lines, for example `^WARN:`.
6. **A density-fitting tensor for the 380-atom trimer does not fit on a GPU.** `qm_single_point.py` uses direct SCF.
7. **Resuming a TZVP run** works with `--guess-chk <its own .chk>`, and saves the cycles already done. Keep the `.chk`
   files: they are git-ignored, and are 0.6 GB each at TZVP.
8. **When the notebook is edited on disk** while JupyterLab is open, use *File → Reload Notebook from Disk* before
   saving from the browser. Never use "Revert to Checkpoint".
