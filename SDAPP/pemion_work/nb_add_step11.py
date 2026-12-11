"""Add (or refresh) notebook step 11, the B97-3c relaxations of the step 10 reversals, on disk.

It writes a write-up cell and a results cell after step 10. The results cell reads qm/relax/*_b973c_traj.npz and is
executed in a throwaway notebook with the notebook's kernel and working directory. Its outputs are copied back (same
approach as nb_add_step10.py). Idempotent: the two cells have fixed ids and are replaced on a re-run. Only for use
when JupyterLab does not have the notebook open; otherwise reload the notebook from disk afterwards. ALCHEMI
environment. Re-run it to refresh the plots while the relaxations progress.

  python nb_add_step11.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

WORK = Path(__file__).resolve().parent
NB = WORK.parent / "pemion-trimer.ipynb"
STEP10_RESULTS = "step10-tzvp-rerank-results"
WRITEUP_ID, RESULTS_ID = "step11-b973c-relax-writeup", "step11-b973c-relax-results"

WRITEUP = r"""### B97-3c relaxations of the reversals (in progress)

*sPPB_type_research_trimer; B97-3c (def2-mTZVP, D3(BJ) + gCP) geometry optimisations on ruby, gas phase, starting from
the AIMNet2+Coulomb+D3 minima. This is option 1 from step 10. The question is whether the DFT reversals survive once
each structure sits in its own DFT minimum, rather than in AIMNet2's.*

**Structures.**
- **pmpmpm:** B0007, the batch 2 DFT-lowest at −74.9 kJ/mol; B0015 for comparison; B0000, the reference.
- **pppppp:** B0002, the DFT-lowest at −61.3 kJ/mol; B0005, second at −31.1 kJ/mol; B0000, the reference.

**Method.**
- **Optimiser:** geomeTRIC, TRIC coordinates, through PySCF with Gaussian "loose" criteria: gmax 2.5·10⁻³ Eh/bohr,
  grms 1.7·10⁻³ Eh/bohr, ΔE 10⁻⁵ Eh and displacement limits.
- **Electronic structure:** gpu4pyscf with density-fitted J (def2-universal-jfit), grid level 2 with grid response.
- **Starting Hessian:** finite differences of AIMNet2 forces (`aimnet_hessian.py`). This cut the gradient from
  4·10⁻² to 6·10⁻³ Eh/bohr in the first step.
- **Queue:** `pemion_work/run_qm_rerank.sh --batch qm/relax_jobs.txt`. Each finished relaxation then gets ωB97M-D3(BJ)
  def2-SVP → def2-TZVP single points (tags `<isomer>_rx_<basin>`).

**Two bugs found and fixed (10 Dec).** The first 9–17 steps of each relaxation, 9–10 Dec, ran on a wrong energy surface
and are not used here.
- **Dispersion frozen at the start.** The D3+gCP hooks were bound to the original SCF object, not to geomeTRIC's
  scanner. Every step after a (re)start therefore used the dispersion energy and gradient of the start geometry.
  - Symptoms: the energy rose where the gradient predicted a fall, with spurious torques of 0.02–0.2 Eh.
  - Restarts at an unchanged geometry jumped by about 0.04 Eh.
- **Grid response off.** Without it, a level-2 grid gives about 10⁻⁴ Eh/bohr of gradient error.
- **Restart point.** The old trajectories are kept as `qm/relax/*_traj_v1.npz`. Each relaxation restarted from its last
  geometry at 23:27 UTC on 10 Dec, with the energy at the AIMNet2 start kept as the reference.
- **Check after the fix:** the energy change along every step matches the gradient prediction ½(g₁+g₂)·Δx, usually to
  within a few percent.

**What the plots show.**
- **Top row:** B97-3c energy at each step, relative to the current energy of the isomer's B0000 relaxation.
- **Bottom row:** the largest gradient component, against the convergence limit.
- **Comparisons are provisional.** Steps are not synchronised between structures, so compare where each curve ends, and
  only once it has flattened.
- **Large drops from the start are expected.** All six structures fall about 290–320 kJ/mol from the AIMNet2 geometry.
  This is a systematic difference between the two methods' geometries for 380 atoms, and it largely cancels between
  isomers.
- **Final ranking.** It will come from the ωB97M-D3(BJ)/def2-TZVP single points at the converged geometries, not from
  B97-3c.
"""

RESULTS = r'''# Step 11, B97-3c relaxations: energy and largest gradient per optimisation step (since the 10 Dec fix)
import glob, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HARTREE_KJ = 2625.49964
RELAX = "pemion_work/qm/relax"
GMAX_LIMIT = 2.5e-3
# fixed colour per basin role: the reference, then the DFT-lowest reversal, then the comparison structure
COLOURS = {"B0000": "#257de0", "B0007": "#f47230", "B0002": "#f47230", "B0015": "#00b894", "B0005": "#00b894"}
ISOMERS = ("pmpmpm", "pppppp")


def kabsch_rmsd(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt((((a @ r) - b) ** 2).sum(1).mean()))


traj = {}
for f in sorted(glob.glob(f"{RELAX}/*_rx_*_b973c_traj.npz")):
    d = np.load(f)
    tag = os.path.basename(f).replace("_b973c_traj.npz", "")
    iso, basin = tag.split("_rx_")
    # frame 0: AIMNet2 start; frame 1: restart placeholder (no energy); frames 2+: steps since the fix
    traj[(iso, basin)] = dict(e0=d["energy"][0], pos0=d["pos"][0], e=d["energy"][2:], g=d["grad"][2:], pos=d["pos"][2:],
                              converged=os.path.exists(f"{RELAX}/{tag}_b973c.json"),
                              mtime=pd.Timestamp(os.path.getmtime(f), unit="s"))

fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex="col", constrained_layout=True)
rows = []
for j, iso in enumerate(ISOMERS):
    ref = traj[(iso, "B0000")]["e"][-1]
    ax_e, ax_g = axes[0, j], axes[1, j]
    for (i2, basin), t in sorted(traj.items()):
        if i2 != iso:
            continue
        x = np.arange(len(t["e"]))
        y = (t["e"] - ref) * HARTREE_KJ
        gmax = np.abs(t["g"]).max(axis=(1, 2))
        c = COLOURS.get(basin, "#666666")
        ax_e.plot(x, y, color=c, lw=2, marker="o", ms=4, label=basin)
        ax_e.annotate(f"{basin}  {y[-1]:+.0f}", (x[-1], y[-1]), xytext=(6, 0), textcoords="offset points",
                      va="center", fontsize=9, color="#191919")
        ax_g.semilogy(x, gmax, color=c, lw=2, marker="o", ms=4, label=basin)
        rows.append({"isomer": iso, "basin": basin, "steps since fix": len(t["e"]),
                     "E rel. B0000 (kJ/mol)": round(float(y[-1]), 1),
                     "relaxation from AIMNet2 geometry (kJ/mol)": round(float((t["e"][-1] - t["e0"]) * HARTREE_KJ), 1),
                     "last step ΔE (kJ/mol)": round(float((t["e"][-1] - t["e"][-2]) * HARTREE_KJ), 2) if len(t["e"]) > 1 else None,
                     "gmax (Eh/bohr)": f"{gmax[-1]:.1e}",
                     "grms (Eh/bohr)": f"{np.sqrt((t['g'][-1] ** 2).mean()):.1e}",
                     "RMSD from AIMNet2 geometry (Å)": round(kabsch_rmsd(t["pos"][-1], t["pos0"]), 2),
                     "converged": t["converged"], "last step (UTC)": t["mtime"].strftime("%d %b %H:%M")})
    ax_g.axhline(GMAX_LIMIT, color="#666666", lw=1, ls="--")
    ax_g.annotate("convergence limit", (0, GMAX_LIMIT), xytext=(2, 3), textcoords="offset points",
                  fontsize=8, color="#666666")
    ax_e.axhline(0, color="#cccccc", lw=1)
    ax_e.set_title(f"{iso}: B97-3c energy relative to B0000 (current)", fontsize=10)
    ax_g.set_title(f"{iso}: largest gradient component", fontsize=10)
    ax_e.set_ylabel("kJ/mol")
    ax_g.set_ylabel("Eh/bohr")
    ax_g.set_xlabel("optimisation step since the 10 Dec fix")
    ax_g.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax_e.legend(frameon=False, fontsize=9, loc="upper right")
    for ax in (ax_e, ax_g):
        ax.grid(True, color="#eeeeee", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
    ax_e.margins(x=0.15)
plt.show()

summary = pd.DataFrame(rows).set_index(["isomer", "basin"])
print("Step 10 TZVP single points at the AIMNet2 geometries, for comparison (kJ/mol vs B0000): "
      "pmpmpm B0007 -74.9, B0015 -11.1; pppppp B0002 -61.3, B0005 -31.1")
summary
'''


def main():
    nb = nbformat.read(NB, as_version=4)
    nb.cells = [c for c in nb.cells if c.get("id") not in (WRITEUP_ID, RESULTS_ID)]
    ids = [c.get("id") for c in nb.cells]
    at = ids.index(STEP10_RESULTS) + 1
    md = nbformat.v4.new_markdown_cell(WRITEUP)
    md["id"] = WRITEUP_ID
    code = nbformat.v4.new_code_cell(RESULTS)
    code["id"] = RESULTS_ID

    tmp = nbformat.v4.new_notebook(metadata=nb.metadata)
    tmp.cells = [nbformat.v4.new_code_cell(RESULTS)]
    NotebookClient(tmp, timeout=600, kernel_name=nb.metadata["kernelspec"]["name"],
                   resources={"metadata": {"path": str(NB.parent)}}).execute()
    errs = [o for o in tmp.cells[0].outputs if o.output_type == "error"]
    if errs:
        raise SystemExit(f"step 11 cell failed: {errs[0].ename}: {errs[0].evalue}")
    code.outputs = tmp.cells[0].outputs
    code.execution_count = None
    nb.cells[at:at] = [md, code]
    nbformat.write(nb, NB)
    print(f"step 11 written at cells {at}-{at + 1}; outputs: {len(code.outputs)}")


if __name__ == "__main__":
    main()
