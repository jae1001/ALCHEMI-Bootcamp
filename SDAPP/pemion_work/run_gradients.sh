#!/bin/bash
# wB97M-D3(BJ)/def2-TZVP forces (qm_gradient.py) for every finished TZVP single point that has none yet, one at a
# time on the GPU given by CUDA_VISIBLE_DEVICES; relaxed (_rx_) structures first. Force labels for fine-tuning AIMNet2
# (plan step 3, 14 Dec 2026). Re-run to pick up new single points; a failed structure is logged and skipped.
#   CUDA_VISIBLE_DEVICES=0 setsid nohup ./run_gradients.sh >> qm/gradients_gpu0.log 2>&1 &
cd "$(dirname "$0")"
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] GPU ${CUDA_VISIBLE_DEVICES:-?} gradients $$: $*"; }
for f in $(ls qm/*_rx_*_def2-tzvp.json; ls qm/*_def2-tzvp.json | grep -v _rx_); do
    tag=$(basename "$f" _def2-tzvp.json)
    [ -f qm/${tag}_def2-tzvp_grad.json ] && continue
    say "start $tag"
    ${QM_PY:-$HOME/qm-venv/bin/python} -W ignore qm_gradient.py "$f"; say "exit $? $tag"
done
say "no gradients left"
