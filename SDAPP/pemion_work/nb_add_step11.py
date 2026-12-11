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

VIEWER_ID = "step11-b973c-relax-viewer"
VIEWER = r'''# Step 11, B97-3c relaxations: step through the geometries of one structure (needs a running kernel)
# Frames: the AIMNet2 start, the steps before the 10 Dec fix (geometries only; their energies are not valid), then the
# steps since the fix. Every frame is aligned onto the start geometry. Dashed lines: acid O-H...O hydrogen bonds,
# coloured by motif (step 12): double H-bond blue, ring of 3 or more SO3H groups orange, open (single/chain) grey.
import glob, os
import numpy as np
import ipywidgets as widgets
import networkx as nx
import py3Dmol
from IPython.display import display

HARTREE_KJ = 2625.49964
RELAX = "pemion_work/qm/relax"


def _symbols(xyz_file):
    with open(xyz_file) as f:
        n = int(f.readline()); f.readline()
        return [f.readline().split()[0] for _ in range(n)]


def _align(x, ref):
    xc, rc = x - x.mean(0), ref - ref.mean(0)
    u, _, vt = np.linalg.svd(xc.T @ rc)
    d = np.sign(np.linalg.det(u @ vt))
    return xc @ (u @ np.diag([1, 1, d]) @ vt) + ref.mean(0)


def _rmsd(a, b):
    return float(np.sqrt(((a - b) ** 2).sum(1).mean()))


relax_frames = {}
for f in sorted(glob.glob(f"{RELAX}/*_rx_*_b973c_traj.npz")):
    tag = os.path.basename(f).replace("_b973c_traj.npz", "")
    cur = np.load(f)
    v1_file = f.replace("_traj.npz", "_traj_v1.npz")
    v1 = np.load(v1_file) if os.path.exists(v1_file) else None
    start = cur["pos"][0]
    frames = [("AIMNet2 start", start, cur["energy"][0], cur["grad"][0])]
    if v1 is not None:
        frames += [("before fix", p, np.nan, None) for p in v1["pos"][1:]]
    frames += [("since fix", p, e, g) for p, e, g in zip(cur["pos"][2:], cur["energy"][2:], cur["grad"][2:])]
    relax_frames[tag] = dict(symbols=_symbols(f"{RELAX}/{tag}_b973c_traj.xyz"), start=start,
                             frames=[(ph, _align(p, start), e, g) for ph, p, e, g in frames])

# reference energy per isomer: the latest energy of its B0000 relaxation (as in the plots above)
relax_ref = {t.split("_rx_")[0]: v["frames"][-1][2] for t, v in relax_frames.items() if t.endswith("_rx_B0000")}


def _acid_hbonds(sym, x, d_oh=1.15, d_ho=2.2):
    sym = np.array(sym)
    o, h = np.where(sym == "O")[0], np.where(sym == "H")[0]
    dist = np.linalg.norm(x[h][:, None] - x[o][None], axis=2)
    out = []
    for i, hi in enumerate(h):
        donor = np.argmin(dist[i])
        if dist[i, donor] > d_oh:
            continue
        for j in np.where(dist[i] < d_ho)[0]:
            if j != donor:
                v1, v2 = x[o[donor]] - x[hi], x[o[j]] - x[hi]
                if np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2) < -0.5:   # O-H...O angle > 120 deg
                    out.append((hi, o[j]))
    return out


def _motifs(sym, x, hb):
    """Classify each acid H-bond by the motif it belongs to: 'double' (2-cycle between two SO3H groups), 'ring'
    (cycle of 3 or more groups) or 'open'. Groups are named by their S atom index."""
    sym = np.array(sym)
    s_idx = np.where(sym == "S")[0]
    o_idx = np.where(sym == "O")[0]
    o_group = {o: s_idx[np.argmin(np.linalg.norm(x[s_idx] - x[o], axis=1))] for o in o_idx}
    h_group = {h: o_group[o_idx[np.argmin(np.linalg.norm(x[o_idx] - x[h], axis=1))]] for h, _ in hb}
    edges = {(h_group[h], o_group[o]): (h, o) for h, o in hb if h_group[h] != o_group[o]}
    g = nx.DiGraph(list(edges))
    kind = {e: "open" for e in edges}
    cycles = list(nx.simple_cycles(g))
    for c in sorted(cycles, key=len):
        for i in range(len(c)):
            e = (c[i], c[(i + 1) % len(c)])
            if kind[e] == "open":
                kind[e] = "double" if len(c) == 2 else "ring"
    counts = {"doubles": sum(len(c) == 2 for c in cycles), "3-rings": sum(len(c) == 3 for c in cycles),
              "4+-rings": sum(len(c) >= 4 for c in cycles), "open": sum(k == "open" for k in kind.values())}
    return [(h, o, kind[e]) for e, (h, o) in edges.items()], counts


MOTIF_COLOURS = {"double": "#257de0", "ring": "#f47230", "open": "#9c9c9c"}


def _xyz(sym, x):
    return f"{len(sym)}\n\n" + "".join(f"{s} {a:.4f} {b:.4f} {c:.4f}\n" for s, (a, b, c) in zip(sym, x))


pick = widgets.Dropdown(options=list(relax_frames), value=list(relax_frames)[1], description="structure")
frame = widgets.IntSlider(min=0, max=len(relax_frames[pick.value]["frames"]) - 1, description="frame",
                          continuous_update=False, layout=widgets.Layout(width="520px"))
play = widgets.Play(interval=1200, min=0, max=frame.max)
widgets.jslink((play, "value"), (frame, "value"))
show_hb = widgets.Checkbox(value=True, description="acid H-bonds", indent=False)
info = widgets.HTML()
out = widgets.Output()


def _draw(*_):
    t = relax_frames[pick.value]
    ph, x, e, g = t["frames"][frame.value]
    iso = pick.value.split("_rx_")[0]
    hb = _acid_hbonds(t["symbols"], x)
    hb_kind, counts = _motifs(t["symbols"], x, hb)
    e_txt = "energy not valid (before the 10 Dec fix)" if np.isnan(e) else (
        f"E = {(e - relax_ref[iso]) * HARTREE_KJ:+.1f} kJ/mol vs {iso} B0000 (latest); "
        f"{(e - t['frames'][0][2]) * HARTREE_KJ:+.1f} kJ/mol vs the AIMNet2 start")
    g_txt = "" if g is None else f"; gmax {np.abs(g).max():.1e} Eh/bohr"
    info.value = (f"<b>{pick.value}</b>, frame {frame.value}/{frame.max} ({ph}): {e_txt}{g_txt}; "
                  f"RMSD from start {_rmsd(x, t['start']):.2f} &Aring;; {len(hb)} acid H-bonds: "
                  f"{counts['doubles']} double, {counts['3-rings']} 3-ring, {counts['4+-rings']} 4+-ring, "
                  f"{counts['open']} open")
    view = py3Dmol.view(width=900, height=600)
    view.addModel(_xyz(t["symbols"], x), "xyz")
    view.setStyle({"stick": {"radius": 0.12, "colorscheme": "grayCarbon"}})
    if show_hb.value:
        for hi, oj, kind in hb_kind:
            view.addCylinder({"start": dict(zip("xyz", map(float, x[hi]))), "end": dict(zip("xyz", map(float, x[oj]))),
                              "radius": 0.09 if kind != "open" else 0.06, "color": MOTIF_COLOURS[kind], "dashed": True})
    view.zoomTo()
    with out:
        out.clear_output(wait=True)
        view.show()


def _new_structure(*_):
    n = len(relax_frames[pick.value]["frames"]) - 1
    frame.max = play.max = n
    frame.value = n          # open at the latest geometry
    _draw()


pick.observe(_new_structure, names="value")
frame.observe(_draw, names="value")
show_hb.observe(_draw, names="value")
display(widgets.VBox([widgets.HBox([pick, show_hb]), widgets.HBox([play, frame]), info, out]))
_new_structure()
'''


def main():
    nb = nbformat.read(NB, as_version=4)
    nb.cells = [c for c in nb.cells if c.get("id") not in (WRITEUP_ID, RESULTS_ID, VIEWER_ID)]
    ids = [c.get("id") for c in nb.cells]
    at = ids.index(STEP10_RESULTS) + 1
    md = nbformat.v4.new_markdown_cell(WRITEUP)
    md["id"] = WRITEUP_ID
    code = nbformat.v4.new_code_cell(RESULTS)
    code["id"] = RESULTS_ID
    view = nbformat.v4.new_code_cell(VIEWER)   # widget cell: tested below, saved without outputs (needs a live kernel)
    view["id"] = VIEWER_ID

    tmp = nbformat.v4.new_notebook(metadata=nb.metadata)
    tmp.cells = [nbformat.v4.new_code_cell(RESULTS), nbformat.v4.new_code_cell(VIEWER)]
    NotebookClient(tmp, timeout=600, kernel_name=nb.metadata["kernelspec"]["name"],
                   resources={"metadata": {"path": str(NB.parent)}}).execute()
    errs = [o for c in tmp.cells for o in c.outputs if o.output_type == "error"]
    if errs:
        raise SystemExit(f"step 11 cell failed: {errs[0].ename}: {errs[0].evalue}")
    code.outputs = tmp.cells[0].outputs
    code.execution_count = None
    nb.cells[at:at] = [md, code, view]
    nbformat.write(nb, NB)
    print(f"step 11 written at cells {at}-{at + 2}; outputs: {len(code.outputs)}")


if __name__ == "__main__":
    main()
