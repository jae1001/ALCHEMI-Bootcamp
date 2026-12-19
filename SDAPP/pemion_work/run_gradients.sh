#!/bin/bash
# wB97M-D3(BJ)/def2-TZVP forces (qm_gradient.py, direct J/K) for every finished TZVP single point that has none yet,
# on the GPU given by CUDA_VISIBLE_DEVICES; tags in qm/grad_priority.txt first
# (17 Dec 2026: the unrelaxed partners of the _rx_ structures, to test energy-force consistency), then relaxed (_rx_) ones. Force labels for fine-tuning AIMNet2
# (plan step 3, 14 Dec 2026). Several workers (one per GPU) share the list through claims qm/claims/grad_<tag>/owner
# (a claim whose worker is gone is taken over). Re-run to pick up new single points.
# Density fitting (qm_gradient.py --df) is not usable here: wB97M's range-separated K made the DF tensors exceed
# pinned host memory for 380 atoms / 8,502 AOs (15 Dec 2026).
#   CUDA_VISIBLE_DEVICES=0 setsid nohup ./run_gradients.sh >> qm/gradients_gpu0.log 2>&1 < /dev/null &
#   optional first argument: a PID to wait for before starting (e.g. an earlier run still using this GPU)
#   DEADLINE="2026-12-21 08:30" (local time, optional): start nothing that may not finish by then, and kill what still runs
cd "$(dirname "$0")"
end=0; if [ -n "$DEADLINE" ]; then end=$(date -d "$DEADLINE" +%s) || exit 2; fi
left() { if [ $end = 0 ]; then echo 99999999; else echo $((end - $(date +%s))); fi; }
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] GPU ${CUDA_VISIBLE_DEVICES:-?} gradients $$: $*"; }
if [ -n "$1" ]; then say "waiting for PID $1"; while kill -0 "$1" 2>/dev/null; do [ $(left) -le 0 ] && { say "deadline, stopping PID $1"; kill "$1"; }; sleep 60; done; fi
mkdir -p qm/claims
claim() {
    (
        flock 9
        d=qm/claims/grad_$1
        owner=$(cat "$d/owner" 2>/dev/null)
        if [ -n "$owner" ] && kill -0 "$owner" 2>/dev/null; then exit 1; fi
        mkdir -p "$d" && echo $$ > "$d/owner"
    ) 9> qm/claims/.lock
}
for f in $(sed "s|.*|qm/&_def2-tzvp.json|" qm/grad_priority.txt 2>/dev/null; ls qm/*_rx_*_def2-tzvp.json; ls qm/*_def2-tzvp.json | grep -v _rx_); do
    tag=$(basename "$f" _def2-tzvp.json)
    [ -f qm/${tag}_def2-tzvp_grad.json ] && continue
    need=27000; [ -f qm/${tag}_def2-tzvp.chk ] || need=45000     # 7.5 h; 12.5 h without a wavefunction to start from
    if [ $(left) -lt $need ]; then say "skip $tag: may not finish before $DEADLINE"; continue; fi
    claim $tag || continue
    while [ "$(df --output=avail -BG . | tail -1 | tr -dc 0-9)" -lt 5 ]; do say "under 5 GB free on disk, waiting"; sleep 600; done
    [ $(left) -lt $need ] && { say "skip $tag: may not finish before $DEADLINE"; continue; }
    say "start $tag"
    timeout -k 60 $(left) ${QM_PY:-$HOME/qm-venv/bin/python} -W ignore qm_gradient.py "$f"; say "exit $? $tag"
done
say "no gradients left"
