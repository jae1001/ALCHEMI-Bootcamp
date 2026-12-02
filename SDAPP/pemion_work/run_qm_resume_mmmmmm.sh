#!/bin/bash
# Resumes the mmmmmm basin-hopping def2-TZVP single point after the instance shut down at 12:35 UTC on 2 Dec
# (cycle 4 of the run started 10:40; orbitals in qm/mmmmmm_bh_B0000_def2-tzvp_interrupted.chk), then writes the pair
# comparisons. Same settings as the other TZVP runs (conv_tol 1e-6, grids level 3).
WORK=/home/ubuntu/workspace/ALCHEMI-Bootcamp/SDAPP/pemion_work
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] $*"; }
cd "$WORK" || exit 1
say "mmmmmm bh def2-TZVP, resumed from the interrupted run's checkpoint"
/home/ubuntu/workspace/.qm-venv/bin/python -W ignore qm_single_point.py --sdf bh/analysis/basins_lowest.sdf \
    --name mmmmmm_B0000 --tag mmmmmm_bh_B0000 --basis def2-tzvp --conv-tol 1e-6 \
    --guess-chk qm/mmmmmm_bh_B0000_def2-tzvp_interrupted.chk
say "exit $?"
/home/ubuntu/workspace/.qm-venv/bin/python qm_pair_compare.py
say "done"
