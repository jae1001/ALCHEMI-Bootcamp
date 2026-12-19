---
name: pemion-aimnet2-dft-validation
description: Pemion trimer study (Dec 2026) - AIMNet2+Coulomb+D3 conformer rankings fail against wB97M-D3(BJ)/def2-TZVP; basin hopping finds AIMNet2 holes; chemical_state() thresholds
metadata:
  node_type: memory
  type: project
  originSessionId: a459f86e-d04d-40e0-9de3-3fb61efcadaf
  modified: 2026-12-03T00:05:00.460Z
---

State as of 2026-12-03 (`SDAPP/pemion-trimer.ipynb` steps 8–9, `SDAPP/pemion_work/`; all pushed to the fork branch `coffee-tutorial-run`):

- **Lowest pairs**, E(basin-hopping lowest) − E(rounds 1+2 lowest), kJ/mol:

  | | AIMNet2 | def2-TZVP |
  |---|---|---|
  | pmpmpm | −109.4 | −22.0 |
  | pppppp (sound basin B0004) | −50.7 | +13.8 |
  | mmmmmm | −80.3 | −76.4 |

  AIMNet2's error is 4–87 kJ/mol, with variable sign. The D3 part is identical in both methods, so the error is in the non-dispersion part.
- **def2-SVP is misleading.** It lands within 7–16 kJ/mol of AIMNet2 but 58–72 kJ/mol from TZVP, because its BSSE favours H-bonds. Use def2-TZVP or better.
- **CH₃SO₃H dimers:** AIMNet2 overbinds by 3.7 / 6.8 / 11.0 kJ/mol (0, 1, 2 H-bonds) against QZVPP with counterpoise. That explains the mmmmmm pair, not the 64–87 kJ/mol pppppp and pmpmpm gaps. Open hypotheses: many-body acid clusters, backbone strain.
- **Basin hopping finds AIMNet2 holes.** One geometry with two H 0.29 Å apart ranked lowest yet is 2,231 kJ/mol higher at DFT. `pemion_lib.chemical_state()` now rejects non-bonded H···H < 1.4 Å, C–H > 1.12 Å and O–H > 1.05 Å. Each threshold sits in an empty gap of the 7,096 accepted minima, and 35 artefacts are removed. Screened analyses live in `*/analysis_screened/`. The original `analysis/` dirs stay, because the qm/*.json files name structures in them.
- **ruby TZVP re-ranking (started 2026-12-03, `run_qm_rerank.sh`, tags `<word>_bhs_B000N`; screened bh basins B0001-B0004 per isomer).** As of 2026-12-04 19:45 UTC: same-family neighbours agree within 0.3-2.5 kJ/mol (pmpmpm B0001/B0002, mmmmmm B0001). But **pppppp B0002 is -61.3 kJ/mol at TZVP vs +5.3 AIMNet2** relative to the screened lowest (orig bh B0004). Checked: clean SCF, normal gap, SVP same sign (-20.5), geometry sound. B0002 and the r12 lowest are extended (Rg 18 A, 3-5 H-bonds); the compact 6-H-bond family is overstabilised by AIMNet2 by about 65 kJ/mol (64.5 and 66.6 in two independent comparisons). Selecting basins by AIMNet2 rank is therefore biased; a diverse batch (H-bond count, Rg) is the proposed next step.
  **Completed 2026-12-05 21:56 UTC; all 12 converged** (`qm_rerank_compare.py` -> `qm/rerank_comparison.json`, commit 764397e). pmpmpm and mmmmmm: AIMNet2 order right (Spearman 1.0, n=5) but spreads compressed, by up to 26 kJ/mol (mmmmmm B0002-B0004 at TZVP +30/+36/+39 vs AIMNet2 +8/+11/+14). pppppp: Spearman 0.5, and B0002 is the TZVP lowest at -61.3 (the only reversal). In notebook step 10 (cells added on disk by `nb_add_step10.py`; re-run it to refresh). **Batch 2** (12 basins chosen for variety by `select_batch2.py`, tags `<word>_b2_<basin>`, `run_qm_rerank.sh --batch qm/batch2_jobs.txt`) finished 2026-12-09 03:17 UTC, all 12 converged; step 10 refreshed, commit 9a17795. Results (TZVP / AIMNet2 vs screened B0000): **pmpmpm B0007 -74.9 / +40.1** (7 H-bonds vs 8 in the B0000 family; SVP -43, same sign) is the new pmpmpm DFT-lowest, and B0015 -11.1 / +59.7 also undercuts B0000. pppppp B0005 -31.1 / +6.7 is second to B0002. mmmmmm B0000 holds; its varied basins are +101 to +178 at TZVP vs +56 to +80 AIMNet2 (AIMNet2 errs the other way). Over all TZVP points: Spearman 0.28 / 0.52 / 0.90 (pmpmpm/pppppp/mmmmmm), max |error| 115 / 67 / 98 kJ/mol. Every SVP->TZVP step moved the reversals the same way by 32-65 kJ/mol, so TZVP basis convergence (QZVP or counterpoise) is unchecked.
- **Open next steps (as of 2026-12-09):** relax the DFT-lowest structures (pmpmpm B0007, pppppp B0002/B0005) at a cheap DFT level; a def2-QZVP or counterpoise check of the reversals; fine-tune or Delta-learn AIMNet2 on the 30 TZVP points; acid cluster and backbone-strain diagnostics.

**Why:** the user's goal is a trustworthy conformer ranking. Every AIMNet2 "improvement" now needs a DFT check, and every energy stays labelled provisional.
**How to apply:** label AIMNet2 energies "sPPB_type_research_trimer; AIMNet2+Coulomb+D3, provisional (no quantum reference)". Never trust a new lowest structure without (a) the current `chemical_state()` and (b) a def2-TZVP single point. Related: [[aimnet2-wrapper-precision]], [[pemion-run-operations]].
- 2026-12-18: from AIMNet2 minima to B97-3c-relaxed geometries, AIMNet2 rises 280-380 kJ/mol more than wB97M/TZVP. The DFT energies are consistent with DFT forces (trapezoid + AIMNet2 curvature, B0007/pppppp B0002 within 50-70 kJ/mol), DFT slope at AIMNet2 minima is -250 to -290 kJ/mol along the path: a real AIMNet2 error. Local checks: S-O/C-S stretch agrees (17 kJ/mol per SO3H, TZVP and QZVP); a pentaaryl-benzene core explains ~12 kJ/mol each. B97-3c S-O is +0.045 A, ~200 kJ/mol nearly constant strain per trimer at TZVP. MSA clusters at QZVP: AIMNet2 overbinds 18-31 kJ/mol (TZVP had 2.3 kJ/mol per H-bond BSSE).

**19 Dec 2026, fine-tuning CV on 15 structures (finetune/cv_15.json):** held-out energy RMSE 164.7 -> 67.4 kJ/mol and force MAE 0.109 -> 0.077 eV/A, but the RMSE gain is almost all the relaxed/unrelaxed split. Ranking of unrelaxed conformers of one isomer got WORSE (mmmmmm gap error 60 -> 121 kJ/mol RMS).
**Why:** RMSE alone hides this. **How to apply:** judge fine-tuned models by the "ranking" lines of finetune_pemion.py; do not run --final for re-screening unless the gap error beats the base model.
