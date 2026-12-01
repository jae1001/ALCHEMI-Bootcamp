#!/bin/bash
# Waits for basin hopping (run_bh.py) to end, commits bh/ and the script changes to the local branch, pushes to the
# fork if bh/PUSH_OK exists, then stops this Brev instance with `brev stop` (fallback: sudo shutdown -h). It stops the
# instance whether the run finished or failed. To cancel during the 2-minute grace period: pkill -f after_bh.sh
WORK=/home/ubuntu/workspace/ALCHEMI-Bootcamp/SDAPP/pemion_work
REPO=/home/ubuntu/workspace/ALCHEMI-Bootcamp
PY=/home/ubuntu/workspace/.alchemi-runtime/venv/bin/python
INSTANCE=nvidia-alchemi-tutorial-4b94f9
PID=$1
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] $*"; }
say "watching run_bh.py (PID $PID); will commit, push and stop Brev instance $INSTANCE afterwards"
while ps -p "$PID" > /dev/null; do sleep 60; done
sleep 20
STATE=$($PY -c "import json; d=json.load(open('$WORK/bh/status.json')); print(d.get('state','unknown'), d.get('iterations_done'))" 2>/dev/null || echo unknown)
say "basin hopping ended: state/iterations '$STATE'"
grep "iteration" "$WORK/bh/run.log" | tail -1 | cut -c1-400
cd "$REPO" || exit 1
git add SDAPP/pemion_work/bh SDAPP/pemion_work/after_bh.sh SDAPP/pemion_work/run_bh.py SDAPP/pemion-trimer.ipynb 2>&1
git commit -q -m "Pemion trimer: basin-hopping results (state/iterations: $STATE)

run_bh.py, 64 Metropolis chains per isomer: per-iteration CSV and gzipped V3000 SDF of every converged intact
minimum, chain state, run log and status. Committed automatically before the instance stops.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && say "committed: $(git log --oneline -1)" || say "nothing new to commit"
if [ -f "$WORK/bh/PUSH_OK" ]; then
    GIT_TERMINAL_PROMPT=0 timeout 120 git push 2>&1 && say "pushed to $(git rev-parse --abbrev-ref --symbolic-full-name @{u})" \
        || say "push FAILED (results are committed locally)"
else
    say "push not enabled (no bh/PUSH_OK); results are committed locally only"
fi
say "stopping Brev instance $INSTANCE in 2 minutes (cancel: pkill -f after_bh.sh)"
sleep 120
if timeout 180 brev stop "$INSTANCE" < /dev/null 2>&1; then
    say "brev stop accepted"
else
    say "brev stop FAILED; falling back to sudo shutdown -h now"
    sudo shutdown -h now "Pemion basin hopping ended ($STATE)"
fi
