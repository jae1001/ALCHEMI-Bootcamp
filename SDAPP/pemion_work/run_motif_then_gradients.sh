#!/bin/bash
# GPU 0 chain (14 Dec 2026), detached: methanesulfonic acid cluster motif test (msa_cluster_geoms.py, ALCHEMI env;
# msa_cluster_dft.py, QM env), then the TZVP force queue (run_gradients.sh). Restart-safe: each stage skips finished
# work (clusters_aimnet.json / the DFT cache / existing _grad.json).
#   CUDA_VISIBLE_DEVICES=0 setsid nohup ./run_motif_then_gradients.sh >> qm/gpu0_chain.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] GPU ${CUDA_VISIBLE_DEVICES:-?} chain $$: $*"; }
while pgrep -f "python msa_cluster_geoms.py" > /dev/null; do sleep 30; done   # a copy started earlier by hand
if [ ! -f msa_diag/clusters_aimnet.json ]; then
    say "AIMNet2 cluster search"
    (cd ../.. && set -a && . environment/runtime.env && set +a && cd SDAPP/pemion_work && \
        ../../.venv/bin/python msa_cluster_geoms.py) 2>&1 | grep -v -i warn; say "cluster search exit ${PIPESTATUS[0]}"
fi
if [ -f msa_diag/clusters_aimnet.json ]; then
    say "cluster DFT"; ${QM_PY:-$HOME/qm-venv/bin/python} -W ignore msa_cluster_dft.py; say "cluster DFT exit $?"
fi
./run_gradients.sh
say "chain done"
