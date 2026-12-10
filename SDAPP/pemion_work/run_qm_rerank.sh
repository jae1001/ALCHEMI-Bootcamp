#!/bin/bash
# def2-TZVP re-ranking of the five lowest screened basins per isomer (bh/analysis_screened: rounds 1+2+basin hopping
# clustered together, AIMNet2 artefacts removed). Started on ruby (2 x RTX A6000) on 3 Dec 2026.
#
# Screened B0000 of each isomer already has a TZVP result under its original id; the coordinates are identical:
#   pmpmpm B0000 = qm/pmpmpm_bh_B0000, mmmmmm B0000 = qm/mmmmmm_bh_B0000, pppppp B0000 = qm/pppppp_bh_B0004.
# New jobs: screened B0001-B0004 per isomer, tag <word>_bhs_B000N ("bhs" keeps them out of qm_pair_compare.py's
# <word>_bh_* glob). Same protocol as run_qm_pairs3.sh: def2-SVP, then def2-TZVP (conv_tol 1e-6) from the projected
# SVP density.
#
# On ruby GPU 0 is often in use for the user's other work: run only the GPU 1 worker unless GPU 0 is confirmed free.
#
# Start or resume (from SDAPP/pemion_work; detached, survives logout and closing the terminal):
#   CUDA_VISIBLE_DEVICES=1 setsid nohup ./run_qm_rerank.sh >> qm/rerank_gpu1.log 2>&1 < /dev/null &
# Options: --after PID     wait for PID (e.g. an orphaned qm_single_point.py) to exit before taking jobs.
#          --batch FILE    take jobs from FILE (lines: <name in sdf> <tag> <sdf>) instead of batch 1.
#                          Batch 2 (7 Dec 2026, chosen by select_batch2.py): --batch qm/batch2_jobs.txt
#                          A 4th field "relax" first relaxes the structure at B97-3c (qm_relax.py, restart-safe) and
#                          then runs the single points at the relaxed geometry (qm/relax/<tag>_b973c.sdf, named <tag>).
#                          Relaxations (9 Dec 2026): --batch qm/relax_jobs.txt
# Stop: kill the worker (bash) PID and its qm_single_point.py child; then just start again.
#
# Loss-free restarts:
#  - Claims (qm/claims/<tag>/owner) record the worker PID; a claim whose worker is gone is taken over.
#  - gpu4pyscf writes the .chk every SCF cycle; an interrupted SVP or TZVP stage restarts from its own .chk, so only
#    the cycle in progress is lost. If that .chk is unreadable, the stage falls back to the normal guess.
#  - After each finished TZVP stage, all qm/*_bhs_* results and these logs are committed on branch coffee-tutorial-run
#    (skipped if another branch is checked out) and pushed when qm/PUSH_OK exists. A failed push is retried next time.
# No shutdown step (this is a workstation).
cd "$(dirname "$0")" || exit 1
QM="${QM_PY:-$HOME/qm-venv/bin/python} -W ignore qm_single_point.py"
SDF=bh/analysis_screened/basins_lowest.sdf
BRANCH=coffee-tutorial-run
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] GPU ${CUDA_VISIBLE_DEVICES:-?} worker $$: $*"; }
run() { say "$*"; $QM "$@"; local rc=$?; say "exit $rc"; return $rc; }
mkdir -p qm/claims

BATCH=
while [ $# -gt 0 ]; do
    case $1 in
        --after) say "waiting for PID $2 to exit"; while kill -0 "$2" 2>/dev/null; do sleep 30; done; shift 2;;
        --batch) BATCH=$2; shift 2;;
        *) say "unknown option $1"; exit 2;;
    esac
done
if [ -n "$BATCH" ]; then
    mapfile -t JOBS < <(grep -v '^\s*#' "$BATCH" | grep -v '^\s*$')
else   # batch 1, ordered by rank, so every isomer gets its next basin before any isomer gets two
    JOBS=()
    for n in 1 2 3 4; do for word in pmpmpm pppppp mmmmmm; do
        JOBS+=("${word}_B000$n ${word}_bhs_B000$n $SDF")
    done; done
fi

claim() {   # claim qm/claims/$1 for this worker; take it over if its worker is gone
    (
        flock 9
        d=qm/claims/$1
        if [ -d "$d" ]; then
            owner=$(cat "$d/owner" 2>/dev/null)
            if [ -n "$owner" ] && kill -0 "$owner" 2>/dev/null; then exit 1; fi
            say "taking over $1 (previous worker ${owner:-unknown} is gone)"
        fi
        mkdir -p "$d" && echo $$ > "$d/owner"
    ) 9> qm/claims/.lock
}

stage() {   # stage <tag> <name> <basis> [extra args]: run, resuming from the stage's own .chk if present (uses $SDF)
    local tag=$1 name=$2 basis=$3; shift 3
    local own=qm/${tag}_${basis}.chk
    if [ -f "$own" ]; then
        say "resuming $tag $basis from its own checkpoint"
        local args=() skip=0
        for x in "$@"; do   # replace any --guess-chk with the stage's own checkpoint
            if [ $skip = 1 ]; then skip=0; continue; fi
            if [ "$x" = --guess-chk ]; then skip=1; continue; fi
            args+=("$x")
        done
        local keep=qm/${tag}_${basis}.resume.chk
        cp "$own" "$keep"       # the run rewrites $own from cycle 0, so guess from a copy
        run --sdf $SDF --name $name --tag $tag --basis $basis "${args[@]}" --guess-chk "$keep" && { rm -f "$keep"; return 0; }
        rm -f "$keep"
        [ -f qm/${tag}_${basis}.json ] && return 0
        say "resume from checkpoint failed; retrying $tag $basis with the normal guess"
        rm -f "$own"
    fi
    run --sdf $SDF --name $name --tag $tag --basis $basis "$@"
}

publish() {   # commit (and push) every finished re-ranking result
    (
        flock 9
        cd ../.. || exit 0
        shopt -s nullglob
        [ "$(git rev-parse --abbrev-ref HEAD)" = "$BRANCH" ] || { say "not on $BRANCH: commit skipped"; exit 0; }
        git add -- SDAPP/pemion_work/qm/*_bhs_*.json SDAPP/pemion_work/qm/*_bhs_*.log SDAPP/pemion_work/qm/*_b2_*.json \
            SDAPP/pemion_work/qm/*_b2_*.log SDAPP/pemion_work/qm/*_rx_*.json SDAPP/pemion_work/qm/*_rx_*.log \
            SDAPP/pemion_work/qm/relax/*.json SDAPP/pemion_work/qm/relax/*.sdf SDAPP/pemion_work/qm/relax/*_traj.npz \
            SDAPP/pemion_work/qm/rerank_gpu*.log SDAPP/pemion_work/qm/relax_gpu*.log
        if ! git diff --cached --quiet -- SDAPP/pemion_work/qm; then
            git commit -q -m "Pemion TZVP re-ranking on ruby: $1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" -- SDAPP/pemion_work/qm && say "committed: $1"
        fi
        if [ -f SDAPP/pemion_work/qm/PUSH_OK ]; then
            GIT_TERMINAL_PROMPT=0 timeout 120 git push -q origin "$BRANCH" && say "pushed" || say "push failed (retried after the next result)"
        fi
    ) 9> qm/claims/.gitlock
}

relax() {   # relax <tag> <name> <sdf>: B97-3c relaxation, resumed after an interruption; up to 6 attempts (GPU OOM restarts resume)
    local i
    for i in 1 2 3 4 5 6; do
        [ -f qm/relax/${1}_b973c.json ] && return 0
        say "relax $1 (attempt $i)"
        ${QM_PY:-$HOME/qm-venv/bin/python} -W ignore qm_relax.py --sdf $3 --name $2 --tag $1; say "relax exit $?"
    done
    [ -f qm/relax/${1}_b973c.json ]
}

for job in "${JOBS[@]}"; do
    read -r name tag SDF mode <<< "$job"
    [ -f qm/${tag}_def2-tzvp.json ] && continue
    claim $tag || continue                                  # a live worker has it
    if [ "$mode" = relax ]; then
        relax $tag $name $SDF || { say "relaxation of $tag failed"; continue; }
        publish "$tag B97-3c relaxation"
        SDF=qm/relax/${tag}_b973c.sdf; name=$tag
    fi
    if [ ! -f qm/${tag}_def2-svp.json ]; then
        stage $tag $name def2-svp || continue
    fi
    stage $tag $name def2-tzvp --conv-tol 1e-6 --guess-chk qm/${tag}_def2-svp.chk && publish "$tag def2-tzvp"
done
say "no jobs left"
