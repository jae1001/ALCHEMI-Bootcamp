#!/bin/bash
# Replaces run_qm_pairs2.sh after the pppppp basin-hopping lowest (B0000) turned out to be an AIMNet2 artefact (two
# non-bonded H 0.29 A apart; DFT +2,231 kJ/mol at SVP). Waits for the running mmmmmm r12 SVP job, then: SVP for the
# mmmmmm basin-hopping lowest and the lowest sound pppppp basin (B0004, min H..H 2.34 A), then def2-TZVP (conv_tol 1e-6)
# from each projected SVP density: pppppp r12, pppppp bh B0004, mmmmmm r12, mmmmmm bh. finalize_qm.sh commits/stops.
WORK=/home/ubuntu/workspace/ALCHEMI-Bootcamp/SDAPP/pemion_work
QM="/home/ubuntu/workspace/.qm-venv/bin/python -W ignore qm_single_point.py"
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] $*"; }
cd "$WORK" || exit 1
R12=production_round2/analysis/basins_lowest.sdf; BH=bh/analysis/basins_lowest.sdf
say "waiting for the running SVP mmmmmm r12 job (PID $1)"; while ps -p "$1" > /dev/null; do sleep 20; done
run() { say "$*"; $QM "$@"; say "exit $?"; }
run --sdf $BH --name mmmmmm_B0000 --tag mmmmmm_bh_B0000 --basis def2-svp
run --sdf $BH --name pppppp_B0004 --tag pppppp_bh_B0004 --basis def2-svp
for spec in "$R12 pppppp_B0000 pppppp_r12_B0000" "$BH pppppp_B0004 pppppp_bh_B0004" \
            "$R12 mmmmmm_B0000 mmmmmm_r12_B0000" "$BH mmmmmm_B0000 mmmmmm_bh_B0000"; do
    set -- $spec
    run --sdf $1 --name $2 --tag $3 --basis def2-tzvp --conv-tol 1e-6 --guess-chk qm/$3_def2-svp.chk
    /home/ubuntu/workspace/.qm-venv/bin/python qm_pair_compare.py
done
say "all pairs done"
