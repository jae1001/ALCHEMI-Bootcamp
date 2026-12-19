# Continuing the pemion work on Brev

Written 19 Dec 2026. ruby's two GPUs stop being available at **09:00 on Monday 21 Dec 2026**. The queue there stops itself by
08:30. This plan covers what is left after that. Everything needed is in git (branch `coffee-tutorial-run`), except the
optional wavefunction files described in section 2.

## 1. Where things stand

| Item | State on 19 Dec, 11:15 |
|---|---|
| TZVP energies of 36 structures, B97-3c relaxations of 6 | done |
| TZVP forces | 23 of 36 done, 2 running; all but about one expected by Monday (`pmpmpm_r12_B0000` is last in the queue) |
| QZVP check of the H-bonded clusters | methanesulfonic acid done; benzenesulfonic acid not run |
| Fine-tuning AIMNet2 | code works (`finetune_pemion.py`); **not good enough to re-screen with** |

**The open question is fine-tuning.** On 15 structures the held-out energy error fell from 165 to 67 kJ/mol, but the error in
the gaps between unrelaxed mmmmmm conformers rose from 60 to 121 kJ/mol. The first folds with 23 structures show overfitting:
under 1 kJ/mol error on the training structures, tens of kJ/mol on unseen ones. Cross-validations with a stronger pull
towards the original weights (`--reg 1` and `10`) are queued on ruby: `finetune/cv*_23*.log`.

**Check what finished before paying for anything:**

```bash
git pull
cd SDAPP/pemion_work
for f in qm/*_def2-tzvp.json; do [ -f ${f%.json}_grad.json ] || echo "no forces: $f"; done
grep -HE "^held out|^ranking" finetune/cv*.log
```

## 2. Set up the instance

Use one GPU with strong double precision. The earlier instance (`g7e.2xlarge`, RTX PRO 6000 Blackwell, 96 GB, 8 vCPU) ran the
DFT about twice as fast as one A6000. The jobs themselves need under 12 GB of GPU memory.

- **Reusing the old instance** (`nvidia-alchemi-tutorial-4b94f9`), if it still exists, is the better choice. Its environments
  are there, and it may still hold the wavefunctions of the structures that have none on ruby. Look for
  `qm/*_r12_B0000_def2-tzvp*.chk` and `qm/pppppp_bh_B0004_def2-tzvp*.chk`. A file named exactly `<tag>_def2-tzvp.chk` is used
  automatically and saves one full SCF. Commit or stash anything uncommitted there, then `git pull`. Its interpreters are elsewhere:
  ```bash
  export QM_PY=/home/ubuntu/workspace/.qm-venv/bin/python
  export ALC_PY=<the ALCHEMI environment's python>      # e.g. from `which python` in a notebook terminal
  ```
- **New instance:** follow sections 2, 3 and 4 of `REPRODUCE_ON_RUBY.md` (clone, `uv sync`, `prewarm_assets.py`, QM environment).
  The driver must support CUDA 13. Allow 40 GB of disk.

Then, from `SDAPP/pemion_work`:

```bash
git push                              # once by hand, so that the credentials are cached
brev login                            # only if the instance should stop itself
CHECK_ONLY=1 ./brev_continue.sh       # tests both environments and the GPU, starts nothing
```

## 3. Run

```bash
PUSH=1 STOP_INSTANCE=<instance name> setsid nohup ./brev_continue.sh > brev_continue.log 2>&1 < /dev/null &
```

It runs three stages, commits and pushes after each, then stops the instance. Leave out `STOP_INSTANCE` to keep it running, and
`PUSH=1` to keep commits local. Pick stages with, for example, `STAGES="forces cv"`. Finished work is skipped on a restart.

| Stage | What | Estimated time, one RTX PRO 6000 |
|---|---|---|
| `forces` | forces still missing | 3-3.5 h per structure, plus about 2 h without a saved wavefunction |
| `bsa` | benzenesulfonic acid clusters at QZVP, density fitting | 1-2 h |
| `cv` | six cross-validations (with and without relaxed structures, `--reg` 0.01, 1, 10) on all forces | 3-6 h |

The times are scaled from ruby's, not measured on Brev. With one structure left, the total is roughly 8-13 h. The `bsa` clusters
are not part of the `cv` comparison with ruby's 23-structure runs, which had no such data: to separate the two effects,
run `STAGES="forces cv bsa"` instead.

## 4. Decide

Read the `ranking, unrelaxed` line of each `finetune/cv*.log`. It gives the error in energy gaps between conformers of one isomer
(AIMNet2, then fine-tuned), on structures the model has not seen. The overall RMSE is misleading here.

- **Clearly better than AIMNet2, for all three isomers** (aim for under 20 kJ/mol): train the final model with the same settings,
  `finetune_pemion.py --final --device cuda --cluster-basis def2-qzvp --reg <best> --suffix _final`. Then re-screen. A small loader that puts
  `finetune/energy_mlp_final.pt` into AIMNet2 for the search scripts **still has to be written**. Check the new lowest
  conformers with TZVP single points before quoting any ranking. Because `--reg` is chosen on the same folds, the winning
  error is slightly optimistic, which makes that DFT check essential.
- **Not better:** stop here. Keep AIMNet2 for generating candidates and DFT for ranking them, as now. More force data of
  the same kind is unlikely to repay its cost.

## 5. Cautions

- Run Python from `pemion_work`, but load `environment/runtime.env` from the repository root (`brev_continue.sh` does this).
- Do not use `--df` in `qm_gradient.py` for the 380-atom structures: it ran out of pinned host memory.
- Do not run the old `after_*.sh` and `run_qm_*.sh` scripts; they belong to earlier runs.
- Gaps from the B97-3c-relaxed geometries carry about +/-10 kJ/mol of uncertainty from over-long S-O bonds.
- For an agent on Brev: copy `agent_memory/` as described in its README first.
