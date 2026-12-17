#!/bin/bash
# GPU 0 chain (17 Dec 2026): wait for the running force calculation (PID $1), run the def2-QZVP basis check on the
# methanesulfonic acid clusters (msa_cluster_dft.py; every SCF is cached, so a restart continues), then go back to the
# force queue. The queue resumes even if the QZVP run fails.
#   CUDA_VISIBLE_DEVICES=0 setsid nohup ./run_qzvp_clusters.sh PID >> qm/qzvp_clusters.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] qzvp clusters $$: $*"; }
if [ -n "$1" ]; then say "waiting for PID $1"; while kill -0 "$1" 2>/dev/null; do sleep 30; done; fi
say "start"
${QM_PY:-$HOME/qm-venv/bin/python} -W ignore msa_cluster_dft.py --basis def2-qzvp --df; say "exit $?"
exec ./run_gradients.sh >> qm/gradients_gpu0.log 2>&1
