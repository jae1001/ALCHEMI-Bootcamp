---
name: ruby-gpu-sharing
description: "On ruby GPU use changes with who else is working - since 2026-12-10 23:45 UTC pemion follow-up may use both GPUs (GPU 1 approved again)"
metadata:
  node_type: memory
  type: feedback
  originSessionId: a006728f-932b-4f0e-82ee-474013c0a24f
  modified: 2026-12-03T16:01:39.645Z
---

On ruby (2 x RTX A6000) the user runs other jobs on GPU 0 (2026-12-03: "I am running other stuff on GPU0 now, so be careful not to block that"). Pemion jobs, such as the TZVP re-ranking queue `SDAPP/pemion_work/run_qm_rerank.sh`, go on GPU 1 only. Exception: on 2026-12-04 the user approved a second re-ranking worker on GPU 0 (GPU 0 was idle); that approval covers this queue only. On 2026-12-07 the user also approved GPU 0 for TZVP batch 2 (`--batch qm/batch2_jobs.txt`); batch 2 finished 2026-12-09. On 2026-12-09 the user approved GPU 0 as well as GPU 1 for the follow-up work (B97-3c relaxations, larger-basis checks, fine-tuning data) while they were away ("feel free to use GPU0 as well as GPU1 if you need it"); that approval covers this follow-up only.

**Current rule (2026-12-09 14:36 UTC):** the user said "move all jobs to GPU0 and leave GPU1 for mow26" (another ruby user running nequip-train on GPU 1). All pemion jobs now run with `CUDA_VISIBLE_DEVICES=0`; do not put anything on GPU 1 until the user says it is free again. This supersedes the GPU 1-only rule above for now.

**Current rule (2026-12-10 ~23:45 UTC):** I asked whether GPU 1 (idle all day) could take the two waiting B97-3c relaxations, and the user said "yes, use GPU 1". Pemion follow-up work may now use both GPUs: 4 relax workers on GPU 0 and 2 on GPU 1. If mow26 (or anyone else) shows up on GPU 1 again, ask before adding more there.

**Current rule (2026-12-19): both ruby GPUs must be free by 09:00 on Monday 2026-12-21** - the user promised them to their student. The force queue runs with `DEADLINE="2026-12-21 08:30"` (run_gradients.sh starts nothing that may not finish and kills leftovers). From then on launch nothing on ruby's GPUs, not even leftovers, until the user says so; CPU-only work (fine-tuning CV) does not use them.

**Why:** the user's own GPU 0 work must not be slowed or blocked by agent-launched jobs.

**How to apply:** pin every pemion launch to the GPU allowed by the current rule (now both, for the follow-up). Ask before using the other GPU, even if `nvidia-smi` shows it idle. To move or free a GPU, kill the worker (bash) and its python child (qm_single_point.py / qm_relax.py) by PID, then start a worker pinned to the allowed GPU: the claim is taken over and the job resumes from its checkpoint or last relaxation step. Related: [[user-compute-setup]], [[pemion-run-operations]].
