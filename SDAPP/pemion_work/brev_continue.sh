#!/bin/bash
# Continue the pemion work on a Brev GPU instance (plan: CONTINUE_ON_BREV.md). One GPU, stages in order, each restartable:
#   1 forces   TZVP forces still missing (run_gradients.sh)        2 bsa   benzenesulfonic acid clusters at QZVP (DF)
#   3 cv       fine-tuning cross-validations on all forces
# After each stage the results are committed, and pushed if PUSH=1. STOP_INSTANCE=<brev name> stops the instance at the end.
#   PUSH=1 STOP_INSTANCE=<name> setsid nohup ./brev_continue.sh > brev_continue.log 2>&1 < /dev/null &
#   STAGES="forces cv" to choose stages;  QM_PY, ALC_PY, GPU to change the interpreters and the card;  CHECK_ONLY=1 to test the setup
cd "$(dirname "$0")" || exit 1
WORK=$PWD; REPO=$(git rev-parse --show-toplevel)
export QM_PY=${QM_PY:-$HOME/qm-venv/bin/python} CUDA_VISIBLE_DEVICES=${GPU:-0}
ALC_PY=${ALC_PY:-$REPO/.venv/bin/python}
say() { echo "[$(date -u '+%F %T') UTC] $*"; }
if [ "$(hostname -s)" = ruby ] && [ -z "$CHECK_ONLY" ]; then say "this is ruby, not Brev: stopping"; exit 1; fi
alc() { ( cd "$REPO" && set -a && . environment/runtime.env && set +a && cd "$WORK" && "$ALC_PY" -W ignore "$@" ); }
# ---- preflight
$QM_PY -c "import gpu4pyscf, cupy, rdkit; print('QM env ok:', gpu4pyscf.__version__, cupy.cuda.runtime.getDeviceProperties(0)['name'].decode())" || { say "QM environment not usable ($QM_PY)"; exit 1; }
alc -c "import torch, pemion_lib; assert torch.cuda.is_available(); print('ALCHEMI env ok: torch', torch.__version__)" || { say "ALCHEMI environment not usable ($ALC_PY)"; exit 1; }
if [ "$PUSH" = 1 ]; then GIT_TERMINAL_PROMPT=0 git push --dry-run || { say "git push does not work: push once by hand first"; exit 1; }; fi
[ -n "$CHECK_ONLY" ] && { say "setup ok"; exit 0; }
save() {
    git add finetune/*.json finetune/*.log qm/*_grad.json qm/*_grad.npz msa_diag/*.json 2>/dev/null
    git diff --cached --quiet || git commit -qm "Pemion on Brev: $1" && say "committed: $1"
    if [ "$PUSH" = 1 ]; then GIT_TERMINAL_PROMPT=0 timeout 120 git push -q && say "pushed" || say "push FAILED (committed locally)"; fi
}
for s in ${STAGES:-forces bsa cv}; do
    say "stage $s"
    case $s in
        forces) ./run_gradients.sh; save "TZVP forces" ;;
        bsa) $QM_PY -W ignore msa_cluster_dft.py --acid bsa --basis def2-qzvp --df; say "exit $?"; save "benzenesulfonic acid clusters at QZVP" ;;
        cv) n=$(ls qm/*_def2-tzvp_grad.npz | wc -l)
            for o in "" "--no-rx"; do for r in 0.01 1 10; do
                t=_n${n}_reg$r; [ -f finetune/cv${o:+_norx}$t.json.done ] && continue
                alc finetune_pemion.py --cv $o --reg $r --suffix $t --device cuda --cluster-basis def2-qzvp > finetune/cv${o:+_norx}$t.log 2>&1 \
                    && touch finetune/cv${o:+_norx}$t.json.done
                say "cv $o reg $r: $(grep -E '^held out|^ranking' finetune/cv${o:+_norx}$t.log | paste -sd';')"
            done; done; save "fine-tuning cross-validations, $n structures" ;;
        *) say "unknown stage $s" ;;
    esac
done
say "all stages ended"
if [ -n "$STOP_INSTANCE" ]; then
    say "stopping $STOP_INSTANCE in 2 minutes (kill $$ to cancel)"; sleep 120
    timeout 180 brev stop "$STOP_INSTANCE" < /dev/null || { say "brev stop failed, shutting down"; sudo shutdown -h now; }
fi
