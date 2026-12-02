"""Screen every stored minimum (rounds 1, 2 and basin hopping) for non-bonded close contacts that chemical_state()
does not test: the closest H..H and H..heavy pair at least three bonds apart. Found after the pppppp basin-hopping
lowest (two H 0.29 A apart) came out 2,231 kJ/mol above its partner at wB97M-D3(BJ)/def2-SVP. Writes
bh/analysis/contact_screen.csv. Run from pemion_work in the ALCHEMI environment."""
import sys, gzip, glob
sys.path.insert(0, ".")
import numpy as np, pandas as pd
from rdkit import Chem
import pemion_lib as L
ISO = ["pppppp", "mmmmmm", "pmpmpm"]
refs = {w: L.with_h(w) for w in ISO}
masks = {}
for w, ref in refs.items():
    dm = Chem.GetDistanceMatrix(ref); sym = np.array([a.GetSymbol() for a in ref.GetAtoms()])
    far = dm >= 3; np.fill_diagonal(far, False)
    H = sym == "H"
    masks[w] = (np.triu(far & H[:, None] & H[None]), np.triu(far & (H[:, None] ^ H[None])))
srcs = [("1", "production/minima_all.sdf", False), ("2", "production_round2/minima_round2.sdf", False)] + \
       [("bh", f, True) for f in sorted(glob.glob("bh/iter_*.sdf.gz"))]
rows = []
for rnd, f, gz in srcs:
    sup = Chem.ForwardSDMolSupplier(gzip.open(f) if gz else open(f, "rb"), removeHs=False, sanitize=False)
    for m in sup:
        if m is None: continue
        w = m.GetProp("word"); p = m.GetConformer().GetPositions()
        d = np.linalg.norm(p[:, None] - p[None], axis=-1)
        hh, hx = masks[w]
        rows.append({"start_id": m.GetProp("_Name"), "word": w, "round": rnd, "energy_eV": float(m.GetProp("energy_eV")),
                     "min_HH": float(d[hh].min()), "min_Hheavy": float(d[hx].min())})
t = pd.DataFrame(rows)
t.to_csv("bh/analysis/contact_screen.csv", index=False)
print(len(t), "minima screened")
for cut in (0.8, 1.2, 1.5):
    print(f"min H..H < {cut} A:", t[t.min_HH < cut].groupby(["word", "round"]).size().to_dict())
print("min H..heavy < 1.2 A:", t[t.min_Hheavy < 1.2].groupby(["word", "round"]).size().to_dict())
print("\nH..H distribution, 1st percentile per round:", t.groupby("round").min_HH.quantile(0.01).round(2).to_dict())
b = pd.read_csv("bh/analysis/basins.csv").merge(t[["start_id", "min_HH", "min_Hheavy"]], left_on="representative", right_on="start_id", how="left")
for w in ISO:
    g = b[b.word == w].head(25)
    print(f"\n{w} lowest 25 basins: bad (H..H<1.5) ranks:", g.index[g.min_HH < 1.5].map(lambda i: int(b.loc[i, 'rank'])).tolist(),
          "| lowest sound basin:", g[g.min_HH >= 1.5].iloc[0][["basin_id", "rel_kJ_mol", "representative", "min_HH", "n_acid_hbonds"]].to_dict() if (g.min_HH >= 1.5).any() else None)
