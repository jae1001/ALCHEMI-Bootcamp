---
name: ruby-gpu-sharing
description: "On ruby, GPU 0 is used for the user's other work - put pemion jobs on GPU 1 only unless told GPU 0 is free"
metadata:
  node_type: memory
  type: feedback
  originSessionId: a006728f-932b-4f0e-82ee-474013c0a24f
  modified: 2026-12-03T16:01:39.645Z
---

On ruby (2 x RTX A6000) the user runs other jobs on GPU 0 (2026-12-03: "I am running other stuff on GPU0 now, so be careful not to block that"). Pemion jobs, such as the TZVP re-ranking queue `SDAPP/pemion_work/run_qm_rerank.sh`, go on GPU 1 only. Exception: on 2026-12-04 the user approved a second re-ranking worker on GPU 0 (GPU 0 was idle); that approval covers this queue only. On 2026-12-07 the user also approved GPU 0 for TZVP batch 2 (`--batch qm/batch2_jobs.txt`); batch 2 finished 2026-12-09. On 2026-12-09 the user approved GPU 0 as well as GPU 1 for the follow-up work (B97-3c relaxations, larger-basis checks, fine-tuning data) while they were away ("feel free to use GPU0 as well as GPU1 if you need it"); that approval covers this follow-up only.

**Why:** the user's own GPU 0 work must not be slowed or blocked by agent-launched jobs.

**How to apply:** set `CUDA_VISIBLE_DEVICES=1` for every pemion launch. Ask before using GPU 0 for anything new, even if `nvidia-smi` shows it idle. If the user needs GPU 0 back, kill the GPU 0 worker and its qm_single_point.py child by PID; the job returns to the queue. Related: [[user-compute-setup]], [[pemion-run-operations]].
