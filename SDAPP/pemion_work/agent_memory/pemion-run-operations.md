---
name: pemion-run-operations
description: How to run long GPU jobs on the user's Brev instance safely - watchers, brev stop, push credentials, PID and restart pitfalls, gpu4pyscf vs CPU
metadata:
  node_type: memory
  type: feedback
  originSessionId: a459f86e-d04d-40e0-9de3-3fb61efcadaf
  modified: 2026-12-03T00:05:11.361Z
---

The user pays per hour for Brev instance `nvidia-alchemi-tutorial-4b94f9` (g7e.2xlarge, RTX PRO 6000 Blackwell 96 GB, 8 vCPU). Every long run gets a watcher script. The watcher waits for the job's PID, commits the results, then pushes, but only if a PUSH_OK file exists (the user approved pushes to the fork `jae1001/ALCHEMI-Bootcamp`, branch `coffee-tutorial-run`, this way). Finally it runs `brev stop`, with `sudo shutdown -h now` as the fallback, after a 2-minute grace period.

Pitfalls met (2026-11-30 to 2026-12-03):
- **`brev stop` fails** with "You are currently logged out" once the CLI login expires (2026-12-02). The fallback shutdown worked. Ask the user to run `! brev login` before an unattended run, and check with `brev ls < /dev/null`.
- **Push credentials are lost on restart.** Git's credential cache lives in memory, so after each restart the user must `git push` once (via `!` or the JupyterLab terminal). Check with `git push --dry-run`.
- **The scratchpad (/tmp/claude-…) is wiped on reboot.** Anything a watcher needs must live in the repo.
- **Watch the right PID.**
  - `pgrep -f` can return several PIDs. Use the real worker or the bash chain's PID.
  - When you replace a job, restart its watcher with the new PID first. A watcher waiting on a killed PID will shut the instance down mid-run.
  - Kill by PID, not `pkill -f <pattern>`, which once killed my own shell.
  - Killing a chain's parent bash with `kill -9` leaves the running python child alive, which is useful for detaching a job from a stop step.
- **The instance can also stop on its own** (2026-12-02 12:35 UTC, cause unknown). TZVP runs resume from their .chk via `--guess-chk`.
- **gpu4pyscf** is slower than CPU PySCF below about 1,000 basis functions (190 s against 28 s for CH₃SO₃H at TZVP). Use the GPU only for the 380-atom trimer, where the density-fitting tensor won't fit, so direct SCF is used.
- **PySCF `verbose=4` copies the running script into its log.** Parse only whole lines such as `^WARN:`.
- **Restarting ruby queue workers (2026-12-09):** never `pgrep -f`/`pkill -f` a pattern that also appears in your own command line: it matches and kills your shell mid-command. Take PIDs from `qm/claims/<tag>/owner` and `pgrep -P <worker>`. Kill the worker (bash) first, then its python child, then re-list with `ps -C python`: a worker can start a retry attempt in between and leave an orphan (PPID 1) that would write the same trajectory as its replacement.
- **B97-3c relaxations (qm_relax.py):** density-fitted J is about 4.5x faster than direct (59 s against about 270 s per SCF cycle, 5,292 AOs). pyscf's geomeTRIC wrapper turns `hessian="file:..."` into an analytic DFT Hessian (hours, then an assertion in gpu4pyscf DF); qm_relax.py patches `geometric_solver._make_hessian` to pass the file through.

**Why:** idle GPU hours cost the user money, and two near-misses (a stale PID, a killed GPU run) almost stopped the instance mid-job.
**How to apply:** before launching anything long, check `brev ls`, `git push --dry-run` and the watcher's PID list. Report the expected finish time. Related: [[jupyter-mcp-saving]], [[pemion-aimnet2-dft-validation]].
- B97-3c relaxations (qm_relax.py, gpu4pyscf DF, grids level 2). **Main bug (found 10 Dec 2026):** `mf.get_dispersion = MethodType(gen_disp_fun(...), mf)` binds the D3+gCP hooks to the original mf/g objects, so a geomeTRIC scanner keeps computing dispersion/gCP at the (re)start geometry. Rebind them to `scanner.base` and `scanner` after `as_scanner()`. Symptoms: energy rising while the gradient predicts a fall, spurious torques of 0.02–0.2 Eh, and jumps of about 0.04 Eh at the same geometry on restart. A fresh fd test passes, so test scanner-vs-fresh instead. Also use `grid_response=True` (1e-4 Eh/bohr gradient error without it). Trajectories before the fix are in `qm/relax/*_traj_v1.npz` (energies invalid). Six relax jobs on one A6000 with grid response OOM repeatedly; run at most 4.
- **Early stop of B97-3c relaxations (12 Dec 2026, user approved):** on 380 atoms geomeTRIC's displacement limits (drms 6.7e-3, dmax 1e-2) can stay unmet for days while energy creeps <0.1 kJ/mol/step. `qm_relax.py --check` / `--finalize` (last 3 steps |dE|<0.1 kJ/mol, gmax_atom<2.5e-3, grms<1.7e-3) writes the .sdf/.json (converged false, stopped_early); then kill only the qm_relax.py python child and the queue worker goes on to SVP->TZVP. Finalize BEFORE killing (else the worker restarts the relax). In shell watchers never test `cmd | tail` in an `if` (pipe status is tail's): that wrongly killed pppppp_rx_B0002 once.
- **TZVP forces (qm_gradient.py, from 15 Dec 2026):** about 6 h per 380-atom structure with direct J/K on an A6000 (SCF from the single point's .chk, 4 cycles, about 2.4 h; gradient about 3.7 h). Density fitting (`--df`) fails: wB97M's range-separated K runs out of pinned host memory (cudaErrorMemoryAllocation in hostAlloc). `run_gradients.sh` uses claims `qm/claims/grad_<tag>`, so run one worker per GPU. Watchers started from the Claude shell die with the session; detach anything that must be followed up (setsid nohup), or check its log at the next review.
- **Check `df -h /` at every status review.** ruby's single 930 GB disk filled on 2026-12-17 00:45 and killed the GPU 1 force worker (idle until 09:27). qm_gradient.py now deletes its own 0.6 GB .chk after success when the single point's .chk exists, and run_gradients.sh waits below 5 GB free. After a disk-full crash, delete the truncated `_grad.chk` before restarting (it is preferred as the SCF guess).
- Source `environment/runtime.env` from the repo root only (its paths are relative to the current directory); from pemion_work it makes a stray `.alchemi-runtime/` and D3 parameters are "missing".
