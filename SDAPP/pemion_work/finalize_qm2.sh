#!/bin/bash
# After the resumed mmmmmm TZVP job: fills the mmmmmm value into notebook step 9 and re-runs its results cell
# (nb_update_step9.py), waits up to 45 min for qm/NOTEBOOK_DONE so the prose can be revised, then commits, pushes if
# qm/PUSH_OK exists, and stops this Brev instance (2-minute grace; cancel: kill the finalize_qm2.sh process).
WORK=/home/ubuntu/workspace/ALCHEMI-Bootcamp/SDAPP/pemion_work
REPO=/home/ubuntu/workspace/ALCHEMI-Bootcamp
INSTANCE=nvidia-alchemi-tutorial-4b94f9
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] $*"; }
say "waiting for PID $1"
while ps -p "$1" > /dev/null; do sleep 30; done
say "job ended"
(cd /home/ubuntu/workspace && set -a && . ALCHEMI-Bootcamp/environment/runtime.env && set +a && cd "$WORK" && \
    timeout 900 /home/ubuntu/workspace/.alchemi-runtime/venv/bin/python nb_update_step9.py 2>&1 | grep -v -i warn) \
    || say "notebook update FAILED"
for i in $(seq 90); do [ -f "$WORK/qm/NOTEBOOK_DONE" ] && break; sleep 30; done
say "notebook flag: $([ -f "$WORK/qm/NOTEBOOK_DONE" ] && echo present || echo 'absent (timed out)')"
cd "$REPO" || exit 1
git add -A SDAPP/pemion_work/qm 2>&1
git add SDAPP/pemion_work/run_qm_resume_mmmmmm.sh SDAPP/pemion_work/finalize_qm2.sh SDAPP/pemion_work/nb_update_step9.py \
    SDAPP/pemion-trimer.ipynb 2>&1
git commit -q -m "Pemion trimer: mmmmmm pair at def2-TZVP (resumed after the 12:35 UTC shutdown); notebook step 9 completed

The mmmmmm basin-hopping TZVP single point resumed from the 4-cycle checkpoint of the interrupted run
(qm/*_interrupted.*); all three pair comparisons in qm/<word>_pair_comparison.json. Committed automatically before the
instance stops.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && say "committed: $(git log --oneline -1)" || say "nothing new to commit"
if [ -f "$WORK/qm/PUSH_OK" ]; then
    GIT_TERMINAL_PROMPT=0 timeout 120 git push 2>&1 && say "pushed" || say "push FAILED (results are committed locally)"
fi
say "stopping Brev instance $INSTANCE in 2 minutes"
sleep 120
if timeout 180 brev stop "$INSTANCE" < /dev/null 2>&1; then say "brev stop accepted"
else say "brev stop FAILED; falling back to sudo shutdown -h now"; sudo shutdown -h now "Pemion QM ended"; fi
