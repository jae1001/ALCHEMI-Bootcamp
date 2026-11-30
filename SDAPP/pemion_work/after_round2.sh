#!/bin/bash
# Waits for round 2 (run_round2.py) to end, clusters rounds 1 + 2 together (analyse_minima.py --round2), commits the
# results to the local branch, pushes them to the fork if production_round2/PUSH_OK exists, then stops this Brev
# instance with `brev stop` (fallback: sudo shutdown -h). It stops the instance whether the run finished or failed.
# To cancel during the 2-minute grace period: pkill -f after_round2.sh
WORK=/home/ubuntu/workspace/ALCHEMI-Bootcamp/SDAPP/pemion_work
REPO=/home/ubuntu/workspace/ALCHEMI-Bootcamp
PY=/home/ubuntu/workspace/.alchemi-runtime/venv/bin/python
INSTANCE=nvidia-alchemi-tutorial-4b94f9
PID=$1
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] $*"; }
say "watching run_round2.py (PID $PID); will analyse, commit, push and stop Brev instance $INSTANCE afterwards"
while ps -p "$PID" > /dev/null; do sleep 60; done
sleep 20
STATE=$($PY -c "import json; print(json.load(open('$WORK/production_round2/status.json')).get('state', 'unknown'))" 2>/dev/null || echo unknown)
say "round 2 ended with state '$STATE'"
if [ "$STATE" = "finished" ]; then
    (cd "$WORK" && timeout 900 $PY analyse_minima.py --round2 > production_round2/analysis.log 2>&1) \
        && say "combined analysis written to production_round2/analysis/" \
        || say "combined analysis FAILED (see production_round2/analysis.log)"
fi
cd "$REPO" || exit 1
git add SDAPP/pemion_work/production_round2 SDAPP/pemion_work/after_round2.sh SDAPP/pemion_work/analyse_minima.py \
    SDAPP/pemion-trimer.ipynb 2>&1
git commit -q -m "Pemion trimer: round-2 search results and combined round 1+2 basin analysis (state: $STATE)

run_round2.py: 384 basin hops from the 16 lowest round-1 basins per isomer and 384 fresh Sobol starts on new
backgrounds; per-chunk CSV/SDF, minima_round2.csv/.sdf, run log and status. analyse_minima.py --round2 clusters
both rounds together into production_round2/analysis/. Committed automatically before the instance stops.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && say "committed: $(git log --oneline -1)" || say "nothing new to commit"
if [ -f "$WORK/production_round2/PUSH_OK" ]; then
    GIT_TERMINAL_PROMPT=0 timeout 120 git push 2>&1 && say "pushed to $(git rev-parse --abbrev-ref --symbolic-full-name @{u})" \
        || say "push FAILED (results are committed locally)"
else
    say "push not enabled (no production_round2/PUSH_OK); results are committed locally only"
fi
say "stopping Brev instance $INSTANCE in 2 minutes (cancel: pkill -f after_round2.sh)"
sleep 120
if timeout 180 brev stop "$INSTANCE" < /dev/null 2>&1; then
    say "brev stop accepted"
else
    say "brev stop FAILED; falling back to sudo shutdown -h now"
    sudo shutdown -h now "Pemion round 2 ended ($STATE)"
fi
