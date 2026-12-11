"""Add (or refresh) notebook step 12, the classification of acid H-bond motifs, on disk.

It writes a write-up cell and a results cell after step 11. The results cell reads the H-bond patterns of all screened
basins (bh/analysis_screened/basins.csv, from analyse_minima.py) and the def2-TZVP single points (qm/*_def2-tzvp.json).
It is executed in a throwaway notebook with the notebook's kernel and working directory, and its outputs are copied
back (same approach as nb_add_step11.py). Idempotent: the cells have fixed ids and are replaced on a re-run. If
JupyterLab has the notebook open, reload it from disk afterwards (File -> Reload Notebook from Disk) without saving the
tab first. ALCHEMI environment.

  python nb_add_step12.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

WORK = Path(__file__).resolve().parent
NB = WORK.parent / "pemion-trimer.ipynb"
ANCHOR = "step11-b973c-relax-viewer"
WRITEUP_ID, RESULTS_ID = "step12-hbond-motifs-writeup", "step12-hbond-motifs-results"

WRITEUP = r"""### Acid H-bond motifs: do they predict the energy?

*sPPB_type_research_trimer; all screened basin-hopping minima (AIMNet2+Coulomb+D3) and the ωB97M-D3(BJ)/def2-TZVP
single points of steps 9-10, gas phase. Energies relative to the screened lowest basin (B0000) of each isomer, kJ/mol.*

**Why.** The relaxations in step 11 show recurring patterns of H-bonds between the twelve SO₃H groups, and the patterns
depend on the p/m sequence.
- Two neighbouring groups bond singly or as a **double H-bond**: a cyclic pair, A→B and B→A. This is the commonest
  pattern in all-p sequences.
- pmpmpm B0007 instead has a **3-fold and a 4-fold H-bond ring** (A→B→C→A).

The question is whether these motifs predict the conformational energy, and whether AIMNet2 handles them correctly.

**How the motifs are classified.**
- **The graph.** Each SO₃H group has one acidic H, so the H-bonds of a structure form a directed graph between the
  groups: donor group → acceptor group, with H···O < 2.2 Å. This is `hbond_pattern` in `analyse_minima.py`.
- **Motifs.** A *double H-bond* is a 2-cycle of the graph, a *ring* is a cycle of 3 or more groups, and an *open*
  H-bond is one that belongs to no cycle (a single bond or part of a chain).
- **One class per structure:** ring ≥3 (if any), else doubles + open, doubles only, open only, or none.
- **Viewer.** The step 11 viewer draws the H-bonds in the same colours: double blue, ring orange, open grey.

**What the data show.**
- **Motif frequency depends on the sequence.**
  - pppppp has about one double H-bond per structure and almost never forms rings: 7 of 1904 basins.
  - Rings appear in 9 % of pmpmpm basins, almost all 3-rings, and in 6 % of mmmmmm basins, with 3- and 4-rings.
  - **pmpmpm B0007 is the lowest-lying ring structure** basin hopping found (AIMNet2 rank 7, +40 kJ/mol). It is also
    the lowest pmpmpm structure at DFT (−75 kJ/mol).
- **At DFT, the motifs do not yet predict the energy.** Over the 27 TZVP structures no motif count correlates with
  the DFT energy (Spearman |ρ| ≤ 0.22). Only two of them contain a ring, and they point opposite ways:
  pmpmpm B0007 is far below its reference, while mmmmmm B0049 (one 4-ring) is at +101 kJ/mol.
- **AIMNet2's error follows the motif, at least in two isomers.**
  - In pmpmpm and pppppp, the compact family with the most H-bonds (8 and 6, mostly double) has errors from −12 to
    +4 kJ/mol.
  - Structures with fewer double H-bonds, or with rings, carry the large positive errors: AIMNet2 puts them too high
    by +38 to +115 kJ/mol.
  - mmmmmm goes the other way, so this is not one simple rule.
  - One possible reason: cyclic (homodromic) H-bond rings get extra cooperative polarisation, a many-body effect that a
    short-range ML potential may underestimate. This is a hypothesis, not a result.

**Next tests (when a GPU is free).**
1. **Cluster models:** benzene- or methanesulfonic acid as a double-H-bonded dimer, open chain, cyclic trimer and
   cyclic tetramer, at ωB97M-D3(BJ)/def2-TZVP and AIMNet2. This gives the binding and cooperativity per H-bond for each
   motif, and AIMNet2's error per motif.
2. **Targeted TZVP on the trimer:** the next lowest ring-containing pmpmpm and mmmmmm basins, each paired with a no-ring
   basin at similar AIMNet2 energy.
3. **Fine-tuning data:** if (1) shows cooperativity that AIMNet2 misses, the fine-tuning set (step 10, option 3)
   must include ring motifs.
"""

RESULTS = r'''# Step 12, acid H-bond motifs: classification of all screened basins, and against the def2-TZVP single points
import glob, json, os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HARTREE_KJ, EV_KJ = 2625.49964, 96.48533212
ISOMERS = ("pppppp", "pmpmpm", "mmmmmm")
CLASSES = ["none", "open only", "doubles only", "doubles + open", "ring ≥3"]
CLASS_COLOURS = dict(zip(CLASSES, ["#9c9c9c", "#00b894", "#257de0", "#6a4ce2", "#f47230"]))
B0000_TAG = {"pmpmpm": "pmpmpm_bh_B0000", "pppppp": "pppppp_bh_B0004", "mmmmmm": "mmmmmm_bh_B0000"}


def motif_features(pattern):
    """pattern: 'donor>acceptor;...' between SO3H groups (S atom maps); NaN for no H-bonds."""
    g = nx.DiGraph()
    if isinstance(pattern, str):
        g.add_edges_from(tuple(map(int, e.split(">"))) for e in pattern.split(";"))
    cycles = list(nx.simple_cycles(g))
    in_cycle = {(c[i], c[(i + 1) % len(c)]) for c in cycles for i in range(len(c))}
    f = {"H-bonds": g.number_of_edges(), "doubles": sum(len(c) == 2 for c in cycles),
         "3-rings": sum(len(c) == 3 for c in cycles), "4+-rings": sum(len(c) >= 4 for c in cycles),
         "open": g.number_of_edges() - len(in_cycle)}
    f["class"] = ("ring ≥3" if f["3-rings"] + f["4+-rings"] else "doubles + open" if f["doubles"] and f["open"]
                  else "doubles only" if f["doubles"] else "open only" if f["open"] else "none")
    return f


basins = pd.read_csv("pemion_work/bh/analysis_screened/basins.csv")
basins = pd.concat([basins, pd.DataFrame(list(basins.hbond_pattern.map(motif_features)))], axis=1)

# --- 1. how often each motif class occurs, per isomer
freq = (basins.groupby("word")["class"].value_counts().unstack(fill_value=0).reindex(index=list(ISOMERS),
                                                                                  columns=CLASSES, fill_value=0))
freq["basins"] = freq.sum(axis=1)
freq["doubles per structure"] = basins.groupby("word").doubles.mean().round(2)
best_ring = basins[basins["class"] == "ring ≥3"].sort_values("rel_kJ_mol").groupby("word").head(1).set_index("word")
freq["lowest ring basin (AIMNet2 kJ/mol)"] = [f"{best_ring.loc[w, 'basin_id']} ({best_ring.loc[w, 'rel_kJ_mol']:.0f})"
                                              if w in best_ring.index else "-" for w in ISOMERS]
print("Motif classes of all screened basins (counts):")
display(freq)

# --- 2. the DFT structures: motif features against TZVP and AIMNet2 energies
rows = []
for f in sorted(glob.glob("pemion_work/qm/*_def2-tzvp.json")):
    tag = os.path.basename(f).replace("_def2-tzvp.json", "")
    word, kind, b = tag.split("_")
    if kind == "r12":                     # rounds 1+2 structures are not in the screened basin set
        continue
    basin = f"{word}_B0000" if tag == B0000_TAG[word] else f"{word}_{b}"
    r = json.load(open(f))
    rows.append({"isomer": word, "basin": basin, "tag": tag, "e": r["e_tot_hartree"], "ea": r["aimnet_energy_eV"],
                 **motif_features(basins.set_index("basin_id").loc[basin, "hbond_pattern"])})
dft = pd.DataFrame(rows)
for w, g in dft.groupby("isomer"):
    ref = g[g.tag == B0000_TAG[w]].iloc[0]
    dft.loc[g.index, "TZVP"] = (g.e - ref.e) * HARTREE_KJ
    dft.loc[g.index, "AIMNet2"] = (g.ea - ref.ea) * EV_KJ
dft["AIMNet2 − TZVP"] = dft.AIMNet2 - dft.TZVP

fig, axes = plt.subplots(2, 3, figsize=(13, 8), constrained_layout=True)
for j, w in enumerate(ISOMERS):
    # top: AIMNet2 energy distribution of the low basins by motif class
    ax = axes[0, j]
    b = basins[(basins.word == w) & (basins.rel_kJ_mol < 150)]
    for k, c in enumerate(CLASSES):
        y = b.loc[b["class"] == c, "rel_kJ_mol"]
        x = k + np.random.default_rng(0).uniform(-0.25, 0.25, len(y))
        ax.scatter(x, y, s=10, alpha=0.5, color=CLASS_COLOURS[c], linewidths=0)
        if len(y):
            ax.annotate(f"n={len(y)}", (k, 152), ha="center", fontsize=8, color="#666666", annotation_clip=False)
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=25, ha="right", fontsize=9)
    ax.set_ylim(-5, 150)
    ax.set_title(f"{w}: AIMNet2 basins below 150 kJ/mol", fontsize=10, pad=14)
    ax.set_ylabel("AIMNet2 energy vs B0000 (kJ/mol)")
    # bottom: DFT vs AIMNet2 for the TZVP structures, coloured by motif class
    ax = axes[1, j]
    g = dft[dft.isomer == w]
    lim = [min(g.TZVP.min(), g.AIMNet2.min()) - 15, max(g.TZVP.max(), g.AIMNet2.max()) + 15]
    ax.plot(lim, lim, color="#cccccc", lw=1)
    for c in CLASSES:
        s = g[g["class"] == c]
        if len(s):
            ax.scatter(s.AIMNet2, s.TZVP, s=60, color=CLASS_COLOURS[c], edgecolors="white", linewidths=1.5,
                       label=c, zorder=3)
    for _, r in g.iterrows():
        ax.annotate(r.basin.split("_")[1], (r.AIMNet2, r.TZVP), xytext=(5, -3), textcoords="offset points",
                    fontsize=8, color="#191919")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("AIMNet2 vs B0000 (kJ/mol)")
    ax.set_ylabel("ωB97M-D3(BJ)/TZVP vs B0000 (kJ/mol)")
    ax.set_title(f"{w}: TZVP vs AIMNet2 (grey line: agreement)", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
for ax in axes.flat:
    ax.grid(True, color="#eeeeee", lw=0.8)
    ax.spines[["top", "right"]].set_visible(False)
plt.show()

print("Spearman rank correlation over the TZVP structures (all isomers pooled):")
print(pd.DataFrame({col: {"vs TZVP energy": spearmanr(dft[col], dft.TZVP)[0],
                          "vs AIMNet2 − TZVP": spearmanr(dft[col], dft["AIMNet2 − TZVP"])[0]}
                    for col in ["H-bonds", "doubles", "open"]}).round(2).to_string())
dft["rings ≥3"] = dft["3-rings"] + dft["4+-rings"]
cols = ["TZVP", "AIMNet2", "AIMNet2 − TZVP", "class", "H-bonds", "doubles", "3-rings", "4+-rings", "open"]
dft.sort_values(["isomer", "TZVP"]).set_index(["isomer", "basin"])[cols].round(1)
'''

def main():
    nb = nbformat.read(NB, as_version=4)
    nb.cells = [c for c in nb.cells if c.get("id") not in (WRITEUP_ID, RESULTS_ID)]
    ids = [c.get("id") for c in nb.cells]
    at = ids.index(ANCHOR) + 1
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
        raise SystemExit(f"step 12 cell failed: {errs[0].ename}: {errs[0].evalue}")
    code.outputs = tmp.cells[0].outputs
    code.execution_count = None
    nb.cells[at:at] = [md, code]
    nbformat.write(nb, NB)
    print(f"step 12 written at cells {at}-{at + 1}; outputs: {len(code.outputs)}")


if __name__ == "__main__":
    main()
