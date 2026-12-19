#!/bin/bash
# reg_scan.sh <PID to wait for> <name> [finetune options]: CVs with a stronger pull to the base weights (19 Dec 2026, ruby).
# Starts nothing after 21:00 on 20 Dec, so that the GPUs are free by Monday 21 Dec 09:00. Needs runtime.env loaded.
pid=$1; name=$2; shift 2
cd "$(dirname "$0")/.." || exit 1
while kill -0 "$pid" 2>/dev/null; do sleep 20; done
for r in 1 10; do
    [ $(date +%s) -gt $(date -d "2026-12-20 21:00" +%s) ] && break
    timeout 4h ../../.venv/bin/python -W ignore finetune_pemion.py --cv "$@" --reg $r --suffix _23_reg$r --device cuda --threads 4 \
        --cluster-basis def2-qzvp > finetune/cv${name}_23_reg$r.log 2>&1
done
