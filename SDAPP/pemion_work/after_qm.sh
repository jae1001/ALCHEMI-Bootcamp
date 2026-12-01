#!/bin/bash
# Waits for the QM timing chain (SVP then 4 TZVP cycles) to end, commits qm_single_point.py and qm/ (JSON + logs; the
# .chk density files are git-ignored and stay on the instance disk), pushes if qm/PUSH_OK exists, then stops this Brev
# instance. To cancel during the 2-minute grace period: kill the after_qm.sh process (ps aux | grep "[a]fter_qm").
WORK=/home/ubuntu/workspace/ALCHEMI-Bootcamp/SDAPP/pemion_work
REPO=/home/ubuntu/workspace/ALCHEMI-Bootcamp
INSTANCE=nvidia-alchemi-tutorial-4b94f9
PID=$1
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] $*"; }
say "watching QM chain (PID $PID); will commit, push and stop Brev instance $INSTANCE afterwards"
while ps -p "$PID" > /dev/null; do sleep 60; done
sleep 10
say "QM chain ended"
grep -h "cycle\|Eh" "$WORK"/qm/*.log 2>/dev/null | tail -0
cd "$REPO" || exit 1
git add SDAPP/pemion_work/qm_single_point.py SDAPP/pemion_work/after_qm.sh SDAPP/pemion_work/qm 2>&1
git commit -q -m "Pemion trimer: gpu4pyscf quantum reference script and def2-SVP / def2-TZVP timing test

qm_single_point.py: wB97M-D3(BJ) single point (direct SCF on the GPU, gas phase, charge 0) on a stored minimum,
writing energy, SCF components and per-cycle timing to qm/<name>_<basis>.json. Timing test on pmpmpm_B0000
(rounds 1+2 lowest): def2-SVP to convergence, then 4 def2-TZVP cycles from the projected SVP density.
Committed automatically before the instance stops.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && say "committed: $(git log --oneline -1)" || say "nothing new to commit"
if [ -f "$WORK/qm/PUSH_OK" ]; then
    GIT_TERMINAL_PROMPT=0 timeout 120 git push 2>&1 && say "pushed to $(git rev-parse --abbrev-ref --symbolic-full-name @{u})" \
        || say "push FAILED (results are committed locally)"
fi
say "stopping Brev instance $INSTANCE in 2 minutes"
sleep 120
if timeout 180 brev stop "$INSTANCE" < /dev/null 2>&1; then
    say "brev stop accepted"
else
    say "brev stop FAILED; falling back to sudo shutdown -h now"
    sudo shutdown -h now "Pemion QM timing ended"
fi
