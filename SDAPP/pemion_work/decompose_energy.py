"""Split E(BH best) - E(rounds 1+2 best) per isomer into AIMNet2 (short range, its own Coulomb switched off), the
added all-pairs Coulomb term and D3(BJ); writes bh/analysis/energy_decomposition.csv.
Run from pemion_work with environment/runtime.env sourced from /home/ubuntu/workspace."""
import sys, gzip, glob, json
from pathlib import Path
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from rdkit import Chem
import pemion_lib as L
from pemion_lib import AIMNet2Wrapper, PipelineGroup, PipelineModelWrapper, PipelineStep, DFTD3ModelWrapper
EV = L.EV_TO_KJ
dev = "cuda"
full = L.build_model(dev)
aim = next(m for m in full.modules() if isinstance(m, AIMNet2Wrapper))
coul = next(m for m in full.modules() if isinstance(m, L.Coulomb64))
d3 = next(m for m in full.modules() if isinstance(m, DFTD3ModelWrapper))
models = {
    "aim": PipelineModelWrapper(groups=[PipelineGroup(steps=[aim], use_autograd=True)]).to(dev).eval(),
    "aim+coul": PipelineModelWrapper(groups=[PipelineGroup(steps=[PipelineStep(aim, wire={"charges": "partial_charges"}), coul], use_autograd=True)]).to(dev).eval(),
    "d3": PipelineModelWrapper(groups=[PipelineGroup(steps=[d3])]).to(dev).eval(),
    "full": full,
}
ISO = ["pppppp", "mmmmmm", "pmpmpm"]

st = json.load(open("bh/state.json")); ref = dict(zip(st["words"], st["reference_eV"]))
df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob("bh/iter_*.csv"))], ignore_index=True)
ok = df[df.status == "minimised_provisional"]
# --screened: skip minima that fail the current chemical_state() (bh/analysis_screened/excluded.csv, from
# analyse_minima.py --bh --screened) and write to bh/analysis_screened/; without it, the original record
SCREENED = "--screened" in sys.argv
OUTDIR = Path("bh/analysis_screened" if SCREENED else "bh/analysis")
if SCREENED:
    ok = ok[~ok.start_id.isin(set(pd.read_csv(OUTDIR / "excluded.csv").start_id))]
want = {ok[ok.word == w].sort_values("energy_eV").start_id.iloc[0]: w for w in ISO}
pos = {}
for f in sorted(glob.glob("bh/iter_*.sdf.gz")):
    for m in Chem.ForwardSDMolSupplier(gzip.open(f), removeHs=False, sanitize=False):
        if m.GetProp("_Name") in want: pos[(want[m.GetProp("_Name")], "BH best")] = m.GetConformer().GetPositions()
for m in Chem.SDMolSupplier("production_round2/analysis/basins_lowest.sdf", removeHs=False, sanitize=False):
    k = (m.GetProp("word"), "rounds 1+2 best")
    pos.setdefault(k, m.GetConformer().GetPositions())
rows = []
for w in ISO:
    mol = L.with_h(w)
    e = {}
    for lab in ("rounds 1+2 best", "BH best"):
        batch = L.Batch.from_data_list([L.to_atomic_data(mol, pos[(w, lab)], dev)])
        e[lab] = {k: float(L.evaluate_batch(mm, batch)[0][0]) for k, mm in models.items()}

    d = {k: (e["BH best"][k] - e["rounds 1+2 best"][k]) * EV for k in models}
    rows.append({"word": w, "dE_full": d["full"], "dE_AIMNet2_short_range": d["aim"],
                 "dE_Coulomb": d["aim+coul"] - d["aim"], "dE_D3": d["d3"],
                 "check_sum_minus_full": d["aim+coul"] + d["d3"] - d["full"]})
out = pd.DataFrame(rows)
print("E(BH best) - E(rounds 1+2 best), kJ/mol; sPPB_type_research_trimer; AIMNet2+Coulomb+D3, provisional (no quantum reference)")
print(out.round(1).to_string(index=False))
out.insert(1, "bh_structure", [k for w in ISO for k, v in want.items() if v == w])
out.to_csv(OUTDIR / "energy_decomposition.csv", index=False)
