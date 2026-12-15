"""H-bond motif test, step 3 (ALCHEMI environment): where does AIMNet2's cluster overbinding come from? Pair by pair, for
the methanesulfonic (msa) and benzenesulfonic (bsa) acid clusters, split AIMNet2+Coulomb+D3 pair interactions
E(ij) - E(i) - E(j) (fragments frozen at the cluster geometry) into its three terms, as in decompose_energy.py:
AIMNet2 network ('short range'), the added all-pairs Coulomb on AIMNet2's charges, and D3(BJ); and compare with the
wB97M-D3(BJ)/def2-TZVP pair interactions from msa_cluster_dft.py's caches.

The D3(BJ) term uses the wB97M-D3(BJ) parameters (course04.d3_settings: a1 0.566, a2 3.128, s8 0.3908), the same
as the DFT's dispersion, so DFT_electronic = DFT - D3 and the error lies entirely in network + Coulomb. Per pair it
also records the acid-acid H-bonds (donor H within 2.2 A of the partner's O, either direction) and the closest
heavy-atom contacts, to see what the overbinding scales with. Same for the many-body part, per cluster.
Writes msa_diag/cluster_split.json and prints a summary.
  python msa_cluster_split.py
"""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
from rdkit import Chem

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
import pemion_lib as L  # noqa: E402
from pemion_lib import AIMNet2Wrapper, DFTD3ModelWrapper, PipelineGroup, PipelineModelWrapper, PipelineStep  # noqa: E402

OUT = WORK / "msa_diag"
EV, H = L.EV_TO_KJ, 2625.499639


def main():
    dev = "cuda"
    model = L.build_model(dev)
    aim = next(m for m in model.modules() if isinstance(m, AIMNet2Wrapper))
    coul = next(m for m in model.modules() if isinstance(m, L.Coulomb64))
    d3 = next(m for m in model.modules() if isinstance(m, DFTD3ModelWrapper))
    parts = {
        "aim": PipelineModelWrapper(groups=[PipelineGroup(steps=[aim], use_autograd=True)]).to(dev).eval(),
        "aim+coul": PipelineModelWrapper(groups=[PipelineGroup(
            steps=[PipelineStep(aim, wire={"charges": "partial_charges"}), coul], use_autograd=True)]).to(dev).eval(),
        "d3": PipelineModelWrapper(groups=[PipelineGroup(steps=[d3])]).to(dev).eval(),
    }

    def split(mol, pos):
        b = L.Batch.from_data_list([L.to_atomic_data(mol, pos, dev)])
        e = {k: float(L.evaluate_batch(mm, b)[0][0]) * EV for k, mm in parts.items()}
        return np.array([e["aim"], e["aim+coul"] - e["aim"], e["d3"]])    # network, Coulomb, D3 (kJ/mol)

    out = {"label": "pair and many-body split of AIMNet2+Coulomb+D3 cluster interactions vs wB97M-D3(BJ)/def2-TZVP; "
                    "kJ/mol; error = AIMNet2 - DFT", "pairs": [], "clusters": []}
    for acid, pre in (("msa", ""), ("bsa", "bsa_")):
        cache = json.loads((OUT / f"{pre}cluster_dft_cache.json").read_text())
        ms = list(Chem.SDMolSupplier(str(OUT / f"{pre}clusters.sdf"), removeHs=False, sanitize=False))
        mono = ms[0]
        n1 = mono.GetNumAtoms()
        sym = np.array([a.GetSymbol() for a in mono.GetAtoms()])
        acid_h = [a.GetIdx() for a in mono.GetAtoms() if a.GetSymbol() == "H" and a.GetNeighbors()[0].GetSymbol() == "O"]
        oxy = np.flatnonzero(sym == "O")
        heavy = np.flatnonzero(sym != "H")
        dim = Chem.CombineMols(mono, mono)
        for m in ms[1:]:
            name = m.GetProp("_Name")
            if f"{name}|0" not in cache:
                continue
            p = m.GetConformer().GetPositions()
            n = len(p) // n1
            frag = [p[i * n1:(i + 1) * n1] for i in range(n)]
            s1 = [split(mono, f) for f in frag]
            e1 = [cache[f"{name}|{i}"]["e"] for i in range(n)]
            tot_ai, tot_dft = np.zeros(3), 0.0
            for i, j in itertools.combinations(range(n), 2):
                if f"{name}|{i}{j}" not in cache:
                    continue
                s2 = split(dim, np.vstack([frag[i], frag[j]])) - s1[i] - s1[j]
                dft = (cache[f"{name}|{i}{j}"]["e"] - e1[i] - e1[j]) * H
                hb = sum(np.linalg.norm(frag[a][h] - frag[b][oxy], axis=1).min() < 2.2
                         for a, b in ((i, j), (j, i)) for h in acid_h)
                dd = np.linalg.norm(frag[i][heavy][:, None] - frag[j][heavy][None], axis=-1)
                row = {"acid": acid, "cluster": name, "pair": f"{i}{j}", "hbonds": int(hb),
                       "heavy_contacts_lt_4A": int((dd < 4.0).sum()), "min_heavy_A": round(float(dd.min()), 2),
                       "DFT": dft, "DFT_electronic": dft - s2[2], "AIMNet2": float(s2.sum()),
                       "AIMNet2_network": float(s2[0]), "AIMNet2_coulomb": float(s2[1]), "D3": float(s2[2])}
                row["error"] = row["AIMNet2"] - dft
                out["pairs"].append(row)
                tot_ai += s2
                tot_dft += dft
            if n > 2 and all(f"{name}|{i}{j}" in cache for i, j in itertools.combinations(range(n), 2)):
                e_full = cache[name]["e"]
                s_full = split(m, p) - sum(s1)                # interaction, per term
                inter_dft = (e_full - sum(e1)) * H
                mb_ai, mb_dft = s_full - tot_ai, inter_dft - tot_dft
                out["clusters"].append({"acid": acid, "cluster": name, "n": n, "many_body_DFT": mb_dft,
                                        "many_body_AIMNet2": float(mb_ai.sum()),
                                        "many_body_network": float(mb_ai[0]), "many_body_coulomb": float(mb_ai[1]),
                                        "many_body_D3": float(mb_ai[2]), "error": float(mb_ai.sum() - mb_dft)})
    (OUT / "cluster_split.json").write_text(json.dumps(out, indent=2))

    pr = out["pairs"]
    print(f"{'pair':28s} {'HB':>2s} {'n<4A':>4s} {'DFT':>7s} {'AIMNet2':>7s} {'error':>6s} | {'network':>8s} {'Coulomb':>8s} {'D3':>6s}")
    for r in pr:
        print(f"{r['cluster'] + ':' + r['pair']:28s} {r['hbonds']:2d} {r['heavy_contacts_lt_4A']:4d} {r['DFT']:7.1f} "
              f"{r['AIMNet2']:7.1f} {r['error']:6.1f} | {r['AIMNet2_network']:8.1f} {r['AIMNet2_coulomb']:8.1f} {r['D3']:6.1f}")
    for acid in ("msa", "bsa"):
        sel = [r for r in pr if r["acid"] == acid and abs(r["DFT"]) > 2]
        err = np.array([r["error"] for r in sel])
        for key in ("hbonds", "heavy_contacts_lt_4A", "D3", "DFT"):
            x = np.array([r[key] for r in sel], float)
            print(f"{acid}: pair error vs {key}: r = {np.corrcoef(x, err)[0, 1]:.2f} (n = {len(sel)})")
        for hb in sorted({r["hbonds"] for r in sel}):
            e = [r["error"] for r in sel if r["hbonds"] == hb]
            print(f"{acid}: {hb} H-bonds: mean pair error {np.mean(e):.1f} kJ/mol over {len(e)} pairs")
    for c in out["clusters"]:
        print(f"{c['cluster']:24s} many-body DFT {c['many_body_DFT']:6.1f} AIMNet2 {c['many_body_AIMNet2']:6.1f} "
              f"(network {c['many_body_network']:6.1f}, Coulomb {c['many_body_coulomb']:6.1f}, D3 {c['many_body_D3']:5.1f})")


if __name__ == "__main__":
    main()
