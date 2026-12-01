#!/bin/bash
# pmpmpm pair at wB97M-D3(BJ)/def2-TZVP (gpu4pyscf): the rounds 1+2 lowest (resumed from the 4-cycle timing checkpoint)
# and the basin-hopping lowest (def2-SVP first, then TZVP from the projected SVP density). conv_tol 1e-6 Eh for both
# TZVP runs. Then compares the DFT energy difference with AIMNet2's, commits qm/ and the scripts, pushes if
# qm/PUSH_OK exists, and stops this Brev instance (2-minute grace; cancel: kill the run_qm_pair.sh process).
WORK=/home/ubuntu/workspace/ALCHEMI-Bootcamp/SDAPP/pemion_work
REPO=/home/ubuntu/workspace/ALCHEMI-Bootcamp
QPY=/home/ubuntu/workspace/.qm-venv/bin/python
INSTANCE=nvidia-alchemi-tutorial-4b94f9
say() { echo "[$(date -u '+%Y-%m-%d %H:%M:%S') UTC] $*"; }
cd "$WORK" || exit 1
QM="$QPY -W ignore qm_single_point.py"
R12="--sdf production_round2/analysis/basins_lowest.sdf --name pmpmpm_B0000 --tag pmpmpm_r12_B0000"
BH="--sdf bh/analysis/basins_lowest.sdf --name pmpmpm_B0000 --tag pmpmpm_bh_B0000"
say "1/3 rounds 1+2 lowest, def2-TZVP, resumed from the timing checkpoint"
$QM $R12 --basis def2-tzvp --conv-tol 1e-6 --guess-chk qm/pmpmpm_r12_B0000_def2-tzvp_timing4.chk; say "exit $?"
say "2/3 basin-hopping lowest, def2-SVP"
$QM $BH --basis def2-svp; say "exit $?"
say "3/3 basin-hopping lowest, def2-TZVP from the projected SVP density"
$QM $BH --basis def2-tzvp --conv-tol 1e-6 --guess-chk qm/pmpmpm_bh_B0000_def2-svp.chk; say "exit $?"
$QPY - <<'PY'
import json
from pathlib import Path
q = Path("qm"); H, EV = 2625.499639, 96.48533212          # kJ/mol per hartree, per eV
out = {"label": "sPPB_type_research_trimer; pmpmpm, E(basin-hopping lowest) - E(rounds 1+2 lowest), kJ/mol; "
                "single points at the AIMNet2+Coulomb+D3 geometries, wB97M-D3(BJ), gas phase"}
for basis in ("def2-svp", "def2-tzvp"):
    a, b = (q / f"pmpmpm_{t}_B0000_{basis}.json" for t in ("r12", "bh"))
    if a.exists() and b.exists():
        a, b = json.loads(a.read_text()), json.loads(b.read_text())
        out[f"dE_{basis}_kJ_mol"] = (b["e_tot_hartree"] - a["e_tot_hartree"]) * H
        out[f"dE_{basis}_dispersion_kJ_mol"] = (b["dispersion_hartree"] - a["dispersion_hartree"]) * H
        out[f"{basis}_converged"] = [a["converged"], b["converged"]]
        out[f"{basis}_overlap_eigenvectors_removed"] = [a.get("overlap_eigenvectors_removed"), b.get("overlap_eigenvectors_removed")]
        out["dE_AIMNet2_Coulomb_D3_kJ_mol"] = (b["aimnet_energy_eV"] - a["aimnet_energy_eV"]) * EV
(q / "pmpmpm_pair_comparison.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
PY
cd "$REPO" || exit 1
git add -A SDAPP/pemion_work/qm SDAPP/pemion_work/qm_single_point.py SDAPP/pemion_work/run_qm_pair.sh 2>&1
git commit -q -m "Pemion trimer: pmpmpm pair at wB97M-D3(BJ)/def2-TZVP (quantum reference single points)

Rounds 1+2 lowest (resumed from the timing checkpoint) and basin-hopping lowest (def2-SVP, then def2-TZVP),
conv_tol 1e-6 Eh; qm/pmpmpm_pair_comparison.json compares the DFT energy difference with AIMNet2+Coulomb+D3.
qm_single_point.py gains --tag and records removed overlap eigenvectors. Committed automatically before the
instance stops.

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" && say "committed: $(git log --oneline -1)" || say "nothing new to commit"
if [ -f "$WORK/qm/PUSH_OK" ]; then
    GIT_TERMINAL_PROMPT=0 timeout 120 git push 2>&1 && say "pushed" || say "push FAILED (results are committed locally)"
fi
say "stopping Brev instance $INSTANCE in 2 minutes"
sleep 120
if timeout 180 brev stop "$INSTANCE" < /dev/null 2>&1; then say "brev stop accepted"
else say "brev stop FAILED; falling back to sudo shutdown -h now"; sudo shutdown -h now "Pemion QM pair ended"; fi
