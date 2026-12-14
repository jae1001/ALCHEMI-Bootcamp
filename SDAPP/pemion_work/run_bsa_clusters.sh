#!/bin/bash
# Benzenesulfonic acid cluster motif test (14 Dec 2026), detached: AIMNet2 search, then wB97M-D3(BJ)/def2-TZVP.
# Restart-safe (skips the search if bsa_clusters_aimnet.json exists; the DFT stage uses its cache).
#   CUDA_VISIBLE_DEVICES=1 setsid nohup ./run_bsa_clusters.sh >> qm/bsa_clusters.log 2>&1 < /dev/null &
cd "$(dirname "$0")"
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] GPU ${CUDA_VISIBLE_DEVICES:-?} bsa $$: $*"; }
if [ ! -f msa_diag/bsa_clusters_aimnet.json ]; then
    say "AIMNet2 cluster search"
    (cd ../.. && set -a && . environment/runtime.env && set +a && cd SDAPP/pemion_work && \
        ../../.venv/bin/python msa_cluster_geoms.py --acid bsa) 2>&1 | grep -v -E -i "warn|dynamo|recompil|detach|values = "
    say "cluster search exit ${PIPESTATUS[0]}"
fi
[ -f msa_diag/bsa_clusters_aimnet.json ] || exit 1
say "cluster DFT"; ${QM_PY:-$HOME/qm-venv/bin/python} -W ignore msa_cluster_dft.py --acid bsa; say "cluster DFT exit $?"
