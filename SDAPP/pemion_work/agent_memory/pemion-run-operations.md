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

**Why:** idle GPU hours cost the user money, and two near-misses (a stale PID, a killed GPU run) almost stopped the instance mid-job.
**How to apply:** before launching anything long, check `brev ls`, `git push --dry-run` and the watcher's PID list. Report the expected finish time. Related: [[jupyter-mcp-saving]], [[pemion-aimnet2-dft-validation]].
