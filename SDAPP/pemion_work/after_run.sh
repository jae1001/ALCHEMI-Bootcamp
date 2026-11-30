#!/bin/bash
# Waits for the production run (run_study.py) to end, commits its results to the local branch, pushes them to the
# fork if production/PUSH_OK exists, then stops this Brev instance with `brev stop` (Brev's own stop, so the console
# and billing see it as stopped). Falls back to `sudo shutdown -h` only if `brev stop` fails. It stops the instance
# whether the run finished or failed. To cancel during the 2-minute grace period: pkill -f after_run.sh
WORK=/home/ubuntu/workspace/ALCHEMI-Bootcamp/SDAPP/pemion_work
REPO=/home/ubuntu/workspace/ALCHEMI-Bootcamp
INSTANCE=nvidia-alchemi-tutorial-4b94f9
PID=$1
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] $*"; }
say "watching run_study.py (PID $PID); will stop Brev instance $INSTANCE afterwards"
while ps -p "$PID" > /dev/null; do sleep 60; done
sleep 20
STATE=$(python3 -c "import json; print(json.load(open('$WORK/production/status.json')).get('state', 'unknown'))" 2>/dev/null || echo unknown)
say "run ended with state '$STATE'"
cd "$REPO" || exit 1
git add SDAPP/pemion_work/production SDAPP/pemion_work/after_run.sh 2>&1
git commit -q -m "Pemion trimer: production search results (state: $STATE)

Results of run_study.py for pppppp, mmmmmm and pmpmpm, 816 starts each: per-chunk CSV and SDF,
minima_all.csv/.sdf when finished, backgrounds, run log and status. Committed automatically
before the instance stops.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && say "committed: $(git log --oneline -1)" || say "nothing new to commit"
if [ -f "$WORK/production/PUSH_OK" ]; then
    GIT_TERMINAL_PROMPT=0 timeout 120 git push 2>&1 && say "pushed to $(git rev-parse --abbrev-ref --symbolic-full-name @{u})" \
        || say "push FAILED (results are committed locally)"
else
    say "push not enabled (no production/PUSH_OK); results are committed locally only"
fi
say "stopping Brev instance $INSTANCE in 2 minutes (cancel: pkill -f after_run.sh)"
sleep 120
if timeout 180 brev stop "$INSTANCE" < /dev/null 2>&1; then
    say "brev stop accepted"
else
    say "brev stop FAILED; falling back to sudo shutdown -h now"
    sudo shutdown -h now "Pemion production run ended ($STATE)"
fi
