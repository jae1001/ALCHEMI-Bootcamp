"""Choose the second TZVP batch on structural variety instead of AIMNet2 rank (7 Dec 2026).

Why: in the first batch (screened bh basins B0000-B0004), the only ranking reversal was pppppp B0002, the one
extended, less H-bonded structure; selecting by AIMNet2 rank under-samples such structures.

Rule, per isomer, over the screened basins (bh/analysis_screened: rounds 1+2+basin hopping, artefacts removed):
  1. candidates: AIMNet2 rel <= WINDOW kJ/mol, no TZVP result yet (batch 1 and the Brev rounds 1+2 lowest);
  2. for each acid H-bond count (basins.csv n_acid_hbonds) not covered by a structure with a TZVP result, in
     increasing AIMNet2 energy of each count's lowest member: take the lowest candidate from a lineage (bh chain,
     or round-1/2 family) not yet used;
  3. fill up to QUOTA: the most extended candidate (largest radius of gyration), then the lowest candidate whose
     lineage is from rounds 1/2 rather than basin hopping, then the lowest candidates of unused lineages.
Writes qm/batch2.sdf (geometries named <basin_id>, with energy_eV and word) and qm/batch2_selection.csv.
Run from pemion_work in the QM environment.
"""
import csv
import gzip
import json
import re
from pathlib import Path

import numpy as np
from rdkit import Chem

WINDOW = 80.0
QUOTA = {"pppppp": 6, "pmpmpm": 3, "mmmmmm": 3}
EV = 96.48533212
SCREENED = Path("bh/analysis_screened")


def lineage(rep, families):
    m = re.match(r"([a-z]+)_bh_(c\d+)_i\d+$", rep)
    return f"bh:{m.group(2)}" if m else f"r12:{families}"


def rg(m):
    P = m.GetConformer().GetPositions()
    return float(np.sqrt(((P - P.mean(0)) ** 2).sum(1).mean()))


def read_sdf(path, wanted):
    f = gzip.open(path) if str(path).endswith(".gz") else open(path, "rb")
    out = {}
    for m in Chem.ForwardSDMolSupplier(f, removeHs=False, sanitize=False):
        if m is not None and m.GetProp("_Name") in wanted:
            out[m.GetProp("_Name")] = m
    return out


basins = list(csv.DictReader(open(SCREENED / "basins.csv")))
by_id = {b["basin_id"]: b for b in basins}

# structures that already have a TZVP result, as screened basin ids
done = {f"{w}_B000{n}" for w in QUOTA for n in range(5)}
assign = {r["start_id"]: r["basin_id"] for r in csv.DictReader(open(SCREENED / "assignment.csv"))}
r12_reps = {}
for f in Path("qm").glob("*_r12_B0000_def2-tzvp.json"):
    word = f.name.split("_")[0]
    r12 = {b["basin_id"]: b for b in csv.DictReader(open("production_round2/analysis/basins.csv"))}
    rep = r12[f"{word}_B0000"]["representative"]
    r12_reps[word] = assign[rep]
    done.add(assign[rep])

cands = {w: [b for b in basins if b["word"] == w and float(b["rel_kJ_mol"]) <= WINDOW and b["basin_id"] not in done]
         for w in QUOTA}

# geometries of every candidate representative: bh iterations, round 2, round 1
need = {b["representative"] for c in cands.values() for b in c}
geo = {}
for p in sorted(Path("bh").glob("iter_*.sdf.gz")) + [Path("production_round2/minima_round2.sdf"),
                                                     Path("production/minima_all.sdf")]:
    geo.update(read_sdf(p, need - geo.keys()))
missing = need - geo.keys()
assert not missing, f"no geometry for {sorted(missing)[:5]}"

picked, rows = [], []
for word, quota in QUOTA.items():
    c = sorted(cands[word], key=lambda b: float(b["rel_kJ_mol"]))
    for b in c:
        b["lineage"] = lineage(b["representative"], b["families"])
        b["rg"] = rg(geo[b["representative"]])
    covered_hb = {int(by_id[d]["n_acid_hbonds"]) for d in done if d.startswith(word)}
    used_lin = {lineage(by_id[d]["representative"], by_id[d]["families"]) for d in done if d.startswith(word)}
    sel = []

    def take(b, why):
        sel.append((b, why))
        used_lin.add(b["lineage"])
        covered_hb.add(int(b["n_acid_hbonds"]))

    for hb in sorted({int(b["n_acid_hbonds"]) for b in c} - covered_hb,
                     key=lambda h: min(float(b["rel_kJ_mol"]) for b in c if int(b["n_acid_hbonds"]) == h)):
        if len(sel) >= quota:
            break
        pool = [b for b in c if int(b["n_acid_hbonds"]) == hb and b["lineage"] not in used_lin and b not in [s[0] for s in sel]]
        if pool:
            take(pool[0], f"lowest with {hb} acid H-bonds (count not yet covered)")
    if len(sel) < quota:
        b = max((b for b in c if b not in [s[0] for s in sel]), key=lambda b: b["rg"])
        take(b, f"most extended candidate (Rg {b['rg']:.1f} A)")
    if len(sel) < quota:
        pool = [b for b in c if b["lineage"].startswith("r12") and b not in [s[0] for s in sel]]
        if pool:
            take(pool[0], "lowest candidate from a round-1/2 lineage")
    for b in c:
        if len(sel) >= quota:
            break
        if b["lineage"] not in used_lin:
            take(b, "lowest candidate of an unused lineage")
    for b, why in sel:
        m = Chem.Mol(geo[b["representative"]])
        m.SetProp("_Name", b["basin_id"])
        m.SetProp("energy_eV", b["energy_eV"])
        m.SetProp("word", word)
        picked.append(m)
        rows.append({"basin_id": b["basin_id"], "qm_tag": f"{word}_b2_{b['basin_id'].split('_')[1]}",
                     "rel_kJ_mol_aimnet": round(float(b["rel_kJ_mol"]), 1), "n_acid_hbonds": b["n_acid_hbonds"],
                     "radius_of_gyration_A": round(b["rg"], 2), "lineage": b["lineage"],
                     "representative": b["representative"], "reason": why})

w = Chem.SDWriter("qm/batch2.sdf")
for m in picked:
    w.write(m)
w.close()
with open("qm/batch2_selection.csv", "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
print(json.dumps({"rounds12_lowest_as_screened_ids": r12_reps}, indent=None))
for r in rows:
    print(f"{r['basin_id']:14s} {r['rel_kJ_mol_aimnet']:6.1f}  hb {r['n_acid_hbonds']}  Rg {r['radius_of_gyration_A']:5.2f}  "
          f"{r['lineage']:14s} {r['reason']}")
