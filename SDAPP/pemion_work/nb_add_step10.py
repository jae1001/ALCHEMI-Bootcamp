"""Add (or refresh) notebook step 10, the def2-TZVP re-ranking on ruby, on disk: a write-up cell and a results cell
after step 9. The results cell is executed in a throwaway notebook with the notebook's kernel and working directory,
and its outputs are copied back (same approach as nb_update_step9.py). Idempotent: the two cells have fixed ids and
are replaced on a re-run. Only for use when JupyterLab does not have the notebook open; otherwise reload the notebook
from disk afterwards (File -> Reload Notebook from Disk). ALCHEMI environment.

  python nb_add_step10.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat
from nbclient import NotebookClient

WORK = Path(__file__).resolve().parent
NB = WORK.parent / "pemion-trimer.ipynb"
STEP9_RESULTS = "11ba6f8b-f05f-4a2d-b6f9-236fb8e890b1"
STEP9_WRITEUP = "02926406-d49b-4464-8f35-70f321f8049b"
WRITEUP_ID, RESULTS_ID = "step10-tzvp-rerank-writeup", "step10-tzvp-rerank-results"

WRITEUP = r"""### TZVP re-ranking on ruby

*sPPB_type_research_trimer; ωB97M-D3(BJ)/def2-TZVP single points at the AIMNet2+Coulomb+D3 geometries, gas phase.
Energies relative to the screened lowest basin (B0000) of each isomer, kJ/mol.*

**Method.** The protocol is the same as in step 9: def2-SVP first, then def2-TZVP to 10⁻⁶ Eh from the projected SVP
density.
- **Machine:** ruby, 2 × RTX A6000. The queue is `pemion_work/run_qm_rerank.sh`, using the QM environment `~/qm-venv`
  (gpu4pyscf 1.9.3, PySCF 2.15.1, cupy 14.2.0 with the CUDA libraries installed as wheels).
- **The queue survives interruptions.** It runs detached, resumes each job from its last SCF checkpoint, and commits
  and pushes every finished result.
- **Timing:** def2-TZVP takes 5.5–8 h per structure on an A6000, about 3× slower than on Brev. def2-SVP takes 40–50 min.
- **Checks:** all 24 batch 1+2 structures converged in 8 cycles, with 0–1 near-linearly-dependent basis vectors removed.
- **B0000:** reuses the Brev single point of the identical structure (coordinates checked equal).

**Batch 1: screened basins B0001–B0004 of each isomer, chosen by AIMNet2 rank** (done 5 Dec; TZVP / AIMNet2, kJ/mol):

| Basin | pmpmpm | pppppp | mmmmmm |
|---|---|---|---|
| B0001 | 3.7 / 4.0 | 10.9 / 0.6 | 2.5 / 5.0 |
| B0002 | 4.2 / 6.2 | **−61.3 / 5.3** | 29.9 / 8.2 |
| B0003 | 9.9 / 13.8 | 5.6 / 5.4 | 36.3 / 11.2 |
| B0004 | 26.4 / 14.7 | 13.9 / 5.5 | 39.3 / 13.7 |
| Rounds 1+2 lowest (step 9) | 22.0 / 109.4 | −13.8 / 50.7 | 76.4 / 80.3 |
| Spearman, B0000–B0004 | 1.00 | 0.50 | 1.00 |

- **pmpmpm and mmmmmm: AIMNet2 orders the five lowest basins correctly, but compresses them.**
  - These are close relatives: mostly from the same basin-hopping chain, with the same H-bond pattern.
  - For mmmmmm, basins 30–39 kJ/mol apart at DFT are only 8–14 kJ/mol apart with AIMNet2.
  - The errors within one family therefore reach about 26 kJ/mol even when the order is right.
- **pppppp: B0002 is the only reversal, and it is the lowest pppppp structure DFT has seen.**
  - It lies 61 kJ/mol below the AIMNet2 favourite (B0000), while AIMNet2 puts it 5 kJ/mol above.
  - The DFT run is sound: clean convergence, a normal HOMO–LUMO gap and the same sign at def2-SVP.
  - The geometry passes `chemical_state()`.
  - B0002 and the rounds 1+2 lowest are the two most extended pppppp structures (radius of gyration about 18 Å, 3–5
    acid H-bonds). Both lie below the compact six-H-bond family at DFT. AIMNet2 favours that compact family by about
    65 kJ/mol in both comparisons (64.5 and 66.6).
- **The D3 part is identical in both methods**, so the errors are in AIMNet2's non-dispersion energy, as in step 9.
  In batch 1 it does not track the errors; across the batch 2 pmpmpm structures it loosely does (the less
  dispersion-bound, less compact structures are the ones AIMNet2 penalises).
- **Selecting by AIMNet2 rank is biased.** It fills the batch with close relatives of the AIMNet2 favourite. Structures
  of the kind that turned out lowest for pppppp are under-sampled, and pmpmpm and mmmmmm may hide similar ones.

**Batch 2: twelve basins chosen for structural variety** (`select_batch2.py`, done 9 Dec on both GPUs).
- **Candidates:** screened basins within 80 kJ/mol of each isomer's lowest (AIMNet2), without a TZVP result yet.
- **Rule:** take the lowest basin for each acid H-bond count not yet covered, each from a lineage (basin-hopping
  chain or round-1/2 family) not yet used. Then the most extended candidate, the lowest round-1/2 lineage, and further
  unused lineages. Six pppppp, three pmpmpm, three mmmmmm.

| Isomer | Basin (acid H-bonds, Rg Å) | TZVP / AIMNet2 |
|---|---|---|
| pmpmpm | B0007 (7, 12.8) | **−74.9 / 40.1** |
| pmpmpm | B0015 (5, 11.6) | **−11.1 / 59.7** |
| pmpmpm | B0017 (4, 11.7) | 22.6 / 62.3 |
| pppppp | B0005 (4, 18.5) | **−31.1 / 6.7** |
| pppppp | B0017 (5, 16.8) | 2.0 / 17.2 |
| pppppp | B0010 (5, 17.3) | 10.7 / 10.7 |
| pppppp | B0435 (3, 18.6) | 20.0 / 66.3 |
| pppppp | B0219 (5, 17.3) | 42.8 / 50.8 |
| pppppp | B0334 (2, 17.0) | 50.0 / 60.9 |
| mmmmmm | B0049 (4, 10.1) | 101.2 / 56.3 |
| mmmmmm | B0062 (8, 10.4) | 123.8 / 60.1 |
| mmmmmm | B0140 (2, 9.6) | 178.3 / 80.0 |

- **pmpmpm has a new DFT-lowest structure: B0007, 75 kJ/mol below the AIMNet2 favourite** (AIMNet2: 40 kJ/mol
  above). B0015 also undercuts B0000. Both are from other lineages, with fewer acid H-bonds than the B0000 family (8).
  All 24 batch 1+2 runs converged in 8 cycles with HOMO–LUMO gaps of 7.7–8.3 eV, and B0007 is lowest at def2-SVP too
  (−43 kJ/mol).
- **pppppp: B0002 (−61) stays lowest;** B0005, another extended structure (Rg 18.5 Å, 4 H-bonds), is second at −31.
- **mmmmmm: B0000 holds.** The three varied structures are 100–180 kJ/mol up at DFT, so AIMNet2 now errs the other
  way, *under*-estimating them by 45–98 kJ/mol.
- **Over all TZVP results per isomer** (9 / 12 / 9 structures): Spearman 0.28 pmpmpm, 0.52 pppppp, 0.90 mmmmmm;
  mean |AIMNet2 − TZVP| 37 / 22 / 32 kJ/mol, maximum 115 / 67 / 98.
- **AIMNet2's error is not a constant compact-family offset.** Its sign depends on the isomer, so a single correction
  will not fix it. For pmpmpm and pppppp the DFT-lowest basin is not the AIMNet2 favourite, and for pmpmpm it is outside the AIMNet2 top 5.
- **Basis caveat.** Going from def2-SVP to def2-TZVP moved every reversal further in the same direction (by 32–65 kJ/mol),
  as expected from reduced basis-set superposition error. A def2-QZVP or counterpoise check on the key pairs would
  show whether TZVP is converged; the remaining error would probably favour these structures further, not less.

**Next options.**
1. Relax the DFT-lowest structures (pmpmpm B0007, pppppp B0002, pppppp B0005) at a cheaper DFT level before trusting
   their geometries, and re-check the ordering.
2. Larger-basis check (def2-QZVP single points, or counterpoise) for B0000 versus the reversals.
3. Fine-tune AIMNet2 (or Δ-learn) on these 30 single points and re-screen; AIMNet2 errors for these trimers reach
   115 kJ/mol.
4. As in step 9: acid trimer/tetramer and backbone-strain diagnostics, to explain the error.
"""

RESULTS = r'''# Step 10, def2-TZVP re-ranking on ruby: more low basins per isomer, relative to the screened lowest basin (B0000),
# DFT against AIMNet2+Coulomb+D3. Reads files only (qm/*.json from pemion_work/run_qm_rerank.sh, QM environment).
# Batch 1: screened B0001-B0004 (AIMNet2 rank). Batch 2: 12 basins chosen for variety (select_batch2.py); its rows
# say "pending" until their jobs finish. Re-run this cell to update. sPPB_type_research_trimer, gas phase.
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rdkit import Chem
from scipy.stats import spearmanr

wd = Path("pemion_work")
qm = wd / "qm"
H, EV = 2625.499639, 96.48533212
REF = {"pmpmpm": "pmpmpm_bh_B0000", "pppppp": "pppppp_bh_B0004", "mmmmmm": "mmmmmm_bh_B0000"}   # = screened B0000
R12 = {"pmpmpm": "pmpmpm_B0190", "pppppp": "pppppp_B0218", "mmmmmm": "mmmmmm_B0143"}   # rounds 1+2 lowest, screened ids
basins = {r["basin_id"]: r for r in csv.DictReader(open(wd / "bh/analysis_screened/basins.csv"))}
batch2 = list(csv.DictReader(open(qm / "batch2_selection.csv")))


def sdf(p):
    return {m.GetProp("_Name"): m for m in Chem.SDMolSupplier(str(p), removeHs=False, sanitize=False) if m}


geo = {**sdf(qm / "batch2.sdf"), **sdf(wd / "bh/analysis_screened/basins_lowest.sdf")}
r12geo = sdf(wd / "production_round2/analysis/basins_lowest.sdf")
for w, b in R12.items():
    geo[b] = r12geo[f"{w}_B0000"]


def rg(m):
    P = m.GetConformer().GetPositions()
    return float(np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean()))


def tzvp(tag):
    f = qm / f"{tag}_def2-tzvp.json"
    return json.loads(f.read_text()) if f.exists() else None


rows = []
for w, ref_tag in REF.items():
    ref = tzvp(ref_tag)
    jobs = [(f"{w}_B0000", ref_tag, "B0000")] + [(f"{w}_B000{n}", f"{w}_bhs_B000{n}", "batch 1") for n in range(1, 5)]
    jobs += [(R12[w], f"{w}_r12_B0000", "rounds 1+2 lowest")]
    jobs += [(b["basin_id"], b["qm_tag"], "batch 2") for b in batch2 if b["basin_id"].startswith(w)]
    for basin, tag, group in jobs:
        d = tzvp(tag)
        rows.append({
            "isomer": w, "basin": basin.split("_")[1], "set": group,
            "AIMNet2": (d["aimnet_energy_eV"] - ref["aimnet_energy_eV"]) * EV if d else float(basins[basin]["rel_kJ_mol"]),
            "TZVP": (d["e_tot_hartree"] - ref["e_tot_hartree"]) * H if d else np.nan,
            "D3 part": (d["dispersion_hartree"] - ref["dispersion_hartree"]) * H if d else np.nan,
            "acid H-bonds": int(basins[basin]["n_acid_hbonds"]), "Rg (A)": rg(geo[basin]),
            "status": ("converged" if d["converged"] else "NOT CONVERGED") if d else "pending"})
df = pd.DataFrame(rows)
df["AIMNet2 - TZVP"] = df["AIMNet2"] - df["TZVP"]
cols = ["basin", "set", "TZVP", "AIMNet2", "AIMNet2 - TZVP", "D3 part", "acid H-bonds", "Rg (A)", "status"]
for w in REF:
    t = df[df.isomer == w].sort_values(["TZVP", "AIMNet2"], na_position="last")
    done = t.dropna(subset=["TZVP"])
    rho = spearmanr(done["AIMNet2"], done["TZVP"])[0]
    low = done.loc[done["TZVP"].idxmin()]
    print(f"\n{w}: {len(done)} structures at TZVP (Spearman vs AIMNet2 {rho:+.2f}); TZVP lowest: {low.basin} "
          f"({low.set}), {low.TZVP:+.1f} kJ/mol vs B0000. Energies in kJ/mol vs screened B0000:")
    display(t[cols].round(1).reset_index(drop=True))

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
style = {"B0000": ("o", "#3d3d3a"), "batch 1": ("o", "#2a78d6"), "rounds 1+2 lowest": ("s", "#8a8984"),
         "batch 2": ("D", "#eda100")}
for ax, w in zip(axes, REF):
    t = df[(df.isomer == w)].dropna(subset=["TZVP"])
    lim = [min(t.AIMNet2.min(), t.TZVP.min()) - 8, max(t.AIMNet2.max(), t.TZVP.max()) + 8]
    ax.plot(lim, lim, color="#c3c2b7", lw=0.8, zorder=0)
    for g, (mk, c) in style.items():
        s = t[t.set == g]
        if len(s):
            ax.scatter(s.AIMNet2, s.TZVP, marker=mk, color=c, s=34, label=g)
    for _, r in t.iterrows():
        ax.annotate(f"{r.basin[1:]} ({r['acid H-bonds']})", (r.AIMNet2, r.TZVP), fontsize=7,
                    xytext=(3, 3), textcoords="offset points", color="#3d3d3a")
    ax.set_title(w, fontsize=10)
    ax.set_xlabel("AIMNet2+Coulomb+D3, kJ/mol")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel("wB97M-D3(BJ)/def2-TZVP, kJ/mol")
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("Relative to the screened lowest basin (B0000); label: basin (acid H-bonds); grey line: perfect agreement",
             fontsize=9)
fig.tight_layout()
plt.show()
'''


def main():
    nb = nbformat.read(NB, as_version=4)
    nb.cells = [c for c in nb.cells if c.get("id") not in (WRITEUP_ID, RESULTS_ID)]
    ids = [c.get("id") for c in nb.cells]
    at = ids.index(STEP9_RESULTS) + 1
    md = nbformat.v4.new_markdown_cell(WRITEUP)
    md["id"] = WRITEUP_ID
    code = nbformat.v4.new_code_cell(RESULTS)
    code["id"] = RESULTS_ID

    # step 9's write-up: point its "re-rank a larger set" option at step 10
    s9 = nb.cells[ids.index(STEP9_WRITEUP)]
    old = "3. Re-rank a larger set of low basins at def2-TZVP on two GPUs (see `pemion_work/REPRODUCE_ON_RUBY.md`)."
    done = "3. *Done 5-9 Dec on ruby: see step 10.* Re-rank a larger set of low basins at def2-TZVP on two GPUs."
    if old in s9.source:
        s9.source = s9.source.replace(old, done)
    s9.source = s9.source.replace("3. *Done 5 Dec on ruby, batch 2 running: see step 10.* Re-rank a larger set of "
                                  "low basins at def2-TZVP on two GPUs.", done)

    tmp = nbformat.v4.new_notebook(metadata=nb.metadata)
    tmp.cells = [nbformat.v4.new_code_cell(RESULTS)]
    NotebookClient(tmp, timeout=600, kernel_name=nb.metadata["kernelspec"]["name"],
                   resources={"metadata": {"path": str(NB.parent)}}).execute()
    errs = [o for o in tmp.cells[0].outputs if o.output_type == "error"]
    if errs:
        raise SystemExit(f"step 10 cell failed: {errs[0].ename}: {errs[0].evalue}")
    code.outputs = tmp.cells[0].outputs
    code.execution_count = None
    nb.cells[at:at] = [md, code]
    nbformat.write(nb, NB)
    print(f"step 10 written at cells {at}-{at + 1}; outputs: {len(code.outputs)}")


if __name__ == "__main__":
    main()
