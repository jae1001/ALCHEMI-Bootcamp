---
name: user-compute-setup
description: The user's compute - per-hour Brev cloud GPU instance plus a local Linux workstation "ruby" with 2 x RTX A6000; wants agent memory kept in the repo
metadata:
  node_type: memory
  type: user
  originSessionId: a459f86e-d04d-40e0-9de3-3fb61efcadaf
  modified: 2026-12-03T00:05:16.959Z
---

- **Two machines.** A Brev cloud instance, billed per hour, and a local workstation named **ruby** with two RTX A6000 (48 GB each). The plan is to move heavier work, such as DFT re-ranking with one job per GPU, onto ruby. The setup guide is `SDAPP/pemion_work/REPRODUCE_ON_RUBY.md`.
- **Wants the agent's memory pushed with the work.** The user asked (2026-12-03) to "record memory so that it can be git-pushed". The memory files are mirrored in `SDAPP/pemion_work/agent_memory/`, so refresh that copy when memories change.
- **Notebook-first working style.** Results go into `SDAPP/pemion-trimer.ipynb` with write-ups. The user often asks for a "review" of the current state after a break.

**How to apply:** default to stopping the Brev instance when work ends. Suggest ruby for long multi-GPU jobs. Keep `agent_memory/` in the repo in sync. Related: [[pemion-run-operations]].

- **Remote notebook access (11 Dec 2026).** The user wanted to view and edit ruby's notebooks from home without downloading them. JupyterLab runs detached on ruby at `127.0.0.1:8888`, started from the repo root through `runtime.env`. Its log, with the token URL, is `.alchemi-runtime/jupyterlab-ruby.log`. The user connects through an SSH tunnel: `ssh -N -L 8888:localhost:8888 jae1001@ruby.msm.cam.ac.uk`. The user may now have `pemion-trimer.ipynb` open there, so before rewriting it on disk (nb_add_step*.py), check whether it is open (see [[jupyter-mcp-saving]]) or tell the user to reload from disk afterwards.
