"""H-bond motif test, step 1 (ALCHEMI environment, GPU): AIMNet2+Coulomb+D3 minima of methanesulfonic acid (CH3SO3H)
trimers and tetramers, classified by their acid-acid H-bond motif, with AIMNet2's many-body split of the interaction.

Why (step 12 of pemion-trimer.ipynb, 14 Dec 2026): in the trimers, structures whose SO3H groups form 3- and 4-membered
H-bond rings (pmpmpm B0007) were placed far too high by AIMNet2 against wB97M-D3(BJ)/def2-TZVP (+115 kJ/mol), while
compact structures built from double H-bonds were nearly right. Hypothesis: AIMNet2 misses part of the cooperative
(non-additive) stabilisation of H-bond rings. The methanesulfonic acid dimers (msa_geoms.py / msa_dft.py) agreed
with DFT to 3-7 kJ/mol, so pairwise H-bonds are fine; this test adds the clusters where cooperativity can appear.

Protocol: random placements of N relaxed monomers (msa_diag/structures.sdf, msa_monomer), the same unrestrained
FIRE2 -> L-BFGS relaxation as msa_geoms.py (fmax 0.002 eV/A), intact structures only. Motif of each minimum from the
directed graph donor molecule -> acceptor molecule (acid H within 2.2 A of an O of the other molecule): a 2-cycle is a
double H-bond, a cycle of 3+ molecules a ring, any other edge open (as in step 12). The lowest minimum of each motif
signature is kept.

For each kept cluster (all AIMNet2+Coulomb+D3, fragments frozen at their cluster geometry):
  binding      = E(cluster) - N E(relaxed monomer)
  interaction  = E(cluster) - sum_i E(i)
  two_body     = sum_{i<j} [E(ij) - E(i) - E(j)]
  many_body    = interaction - two_body               (the cooperative, non-additive part)
Writes msa_diag/clusters.sdf (monomer, then each cluster) and msa_diag/clusters_aimnet.json. msa_cluster_dft.py does
the same with wB97M-D3(BJ)/def2-TZVP.

--acid bsa (14 Dec 2026): benzenesulfonic acid (C6H5SO3H) instead, closer to the aryl SO3H of the trimers (adds the
aryl ring: ring-ring and SO3H-pi contacts). Monomer relaxed here with AIMNet2 (8 starts, lowest kept); dimers too
(N = 2, 3, 4). Writes msa_diag/bsa_clusters.sdf and msa_diag/bsa_clusters_aimnet.json.
  python msa_cluster_geoms.py [--acid bsa]
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
import engines as E  # noqa: E402
import pemion_lib as L  # noqa: E402

OUT = WORK / "msa_diag"
EV = L.EV_TO_KJ
S = {"batch_size": 64, "fire_fmax": 0.02, "fire_steps": 2000, "final_fmax": 0.002, "final_steps": 10000,
     "refill_every": 10}
N_STARTS = {2: 256, 3: 512, 4: 768}
ACIDS = {"msa": {"smiles": "CS(=O)(=O)O", "sizes": (3, 4), "prefix": "", "min_centre_A": 4.0, "box": 2.6},
         "bsa": {"smiles": "OS(=O)(=O)c1ccccc1", "sizes": (2, 3, 4), "prefix": "bsa_", "min_centre_A": 5.5,
                 "box": 3.6}}
SEED, HB_CUT = 42_000_000, 2.2


def hbond_graph(mol, pos, n1, n):
    """Directed graph donor molecule -> acceptor molecule."""
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    mol_of = np.arange(n * n1) // n1
    oxy = [a.GetIdx() for a in mol.GetAtoms() if a.GetSymbol() == "O"]
    for a in mol.GetAtoms():
        if a.GetSymbol() == "H" and a.GetNeighbors()[0].GetSymbol() == "O":
            i = a.GetIdx()
            other = [o for o in oxy if mol_of[o] != mol_of[i]]
            d = np.linalg.norm(pos[other] - pos[i], axis=1)
            if d.min() < HB_CUT:
                g.add_edge(int(mol_of[i]), int(mol_of[other[int(d.argmin())]]))
    return g


def motif(g):
    """Signature like 'ring4', 'ring3+open1', 'double1+open1', 'open2' (same rules as step 12)."""
    cyc = list(nx.simple_cycles(g))
    doubles = [c for c in cyc if len(c) == 2]
    rings = sorted(len(c) for c in cyc if len(c) >= 3)
    in_cycle = set()
    for c in cyc:
        in_cycle |= {(c[k], c[(k + 1) % len(c)]) for k in range(len(c))}
    n_open = sum(e not in in_cycle for e in g.edges)
    parts = [f"ring{r}" for r in rings] + ([f"double{len(doubles)}"] if doubles else []) + \
            ([f"open{n_open}"] if n_open else [])
    return "+".join(parts) or "none", {"hbonds": g.number_of_edges(), "doubles": len(doubles), "rings": rings,
                                       "open": n_open, "edges": sorted(g.edges)}


def relaxed_monomer(model, smiles, dev):
    mono = Chem.AddHs(Chem.MolFromSmiles(smiles))
    starts = []
    for k in range(8):
        c = Chem.Mol(mono)
        AllChem.EmbedMolecule(c, randomSeed=SEED + k)
        starts.append(c.GetConformer().GetPositions())
    n1 = mono.GetNumAtoms()
    res = E.run_unrestrained(model, [L.to_atomic_data(mono, p, dev, simulation_id=j) for j, p in enumerate(starts)],
                             S, n1, dev)
    ok = [j for j in res if res[j][0] is not None]
    en, _ = E.evaluate(model, [mono] * len(ok), [res[j][0] for j in ok], S, dev)
    pos = res[ok[int(np.argmin(en))]][0]
    assert L.chemical_state(mono, pos) == "intact"
    return mono, pos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acid", choices=ACIDS, default="msa")
    acid = ap.parse_args().acid
    A = ACIDS[acid]
    dev = "cuda"
    model = L.build_model(dev)
    if acid == "msa":
        mono = next(m for m in Chem.SDMolSupplier(str(OUT / "structures.sdf"), removeHs=False, sanitize=False)
                    if m.GetProp("_Name") == "msa_monomer")
        mono_pos = mono.GetConformer().GetPositions()
    else:
        mono, mono_pos = relaxed_monomer(model, A["smiles"], dev)
    n1 = mono.GetNumAtoms()
    c0 = mono_pos - mono_pos.mean(0)
    rng = np.random.default_rng(SEED)

    def energy(mols, pos):
        return E.evaluate(model, mols, pos, S, dev)[0]

    e_mono = energy([mono], [mono_pos])[0]
    rec = {"label": f"{acid}: " + "methanesulfonic acid clusters, H-bond motif test; AIMNet2+Coulomb+D3 (pemion_lib.build_model), "
                    "gas phase; energies in kJ/mol", "settings": {**S, "n_starts": N_STARTS, "seed": SEED,
                                                                  "hbond_cut_A": HB_CUT},
           "monomer_energy_eV": e_mono, "clusters": []}
    w = Chem.SDWriter(str(OUT / f"{A['prefix']}clusters.sdf"))
    w.write(E.to_mol(mono, mono_pos, f"{acid}_monomer", {"energy_eV": e_mono}))
    for n in A["sizes"]:
        clus = mono
        for _ in range(n - 1):
            clus = Chem.CombineMols(clus, mono)
        starts = []
        while len(starts) < N_STARTS[n]:
            centres = rng.uniform(-1, 1, size=(n, 3)) * (A["box"] + 0.5 * n)
            dc = np.linalg.norm(centres[:, None] - centres[None], axis=-1)[np.triu_indices(n, 1)]
            if dc.min() < A["min_centre_A"]:
                continue
            p = np.vstack([Rotation.random(random_state=rng).apply(c0) + c for c in centres])
            mol_of = np.arange(n * n1) // n1
            d = np.linalg.norm(p[:, None] - p[None], axis=-1)
            if d[mol_of[:, None] != mol_of[None]].min() > 1.6:
                starts.append(p)
        datas = [L.to_atomic_data(clus, p, dev, simulation_id=j) for j, p in enumerate(starts)]
        res = E.run_unrestrained(model, datas, S, n * n1, dev)
        ok = [j for j in res if res[j][0] is not None]
        en, fm = E.evaluate(model, [clus] * len(ok), [res[j][0] for j in ok], S, dev)
        found = []
        for j, e, f in zip(ok, en, fm):
            p = res[j][0]
            if f > S["final_fmax"] or L.chemical_state(clus, p) != "intact":
                continue
            g = hbond_graph(clus, p, n1, n)
            if not nx.is_weakly_connected(g):
                continue                                  # keep clusters held together by acid-acid H-bonds
            sig, info = motif(g)
            found.append({"energy_eV": e, "sig": sig, "info": info, "pos": p})
        found.sort(key=lambda r: r["energy_eV"])
        counts = {}
        for r in found:
            counts[r["sig"]] = counts.get(r["sig"], 0) + 1
        print(f"N={n}: {len(found)}/{N_STARTS[n]} converged, intact, H-bond connected; motifs: {counts}", flush=True)
        keep = {}
        for r in found:
            keep.setdefault(r["sig"], r)
        for sig, r in sorted(keep.items(), key=lambda kv: kv[1]["energy_eV"]):
            p = r["pos"]
            name = f"{acid}_n{n}_{sig.replace('+', '_')}"
            frag = [p[i * n1:(i + 1) * n1] for i in range(n)]
            e1 = energy([mono] * n, frag)
            pairs = list(itertools.combinations(range(n), 2))
            dim = Chem.CombineMols(mono, mono)
            e2 = energy([dim] * len(pairs), [np.vstack([frag[i], frag[j]]) for i, j in pairs])
            inter = (r["energy_eV"] - sum(e1)) * EV
            two = sum((e2[k] - e1[i] - e1[j]) * EV for k, (i, j) in enumerate(pairs))
            d = {"name": name, "n": n, "motif": sig, **r["info"], "energy_eV": r["energy_eV"],
                 "rel_to_lowest_same_n_kJ": (r["energy_eV"] - found[0]["energy_eV"]) * EV,
                 "times_found_within_0.1kJ": sum(abs(x["energy_eV"] - r["energy_eV"]) * EV < 0.1 for x in found),
                 "binding_kJ": (r["energy_eV"] - n * e_mono) * EV, "interaction_kJ": inter, "two_body_kJ": two,
                 "many_body_kJ": inter - two,
                 "pair_interactions_kJ": {f"{i}{j}": (e2[k] - e1[i] - e1[j]) * EV for k, (i, j) in enumerate(pairs)}}
            rec["clusters"].append(d)
            w.write(E.to_mol(clus, p, name, {"energy_eV": r["energy_eV"], "motif": sig}))
            print(f"  {name}: rel {d['rel_to_lowest_same_n_kJ']:.1f}, binding {d['binding_kJ']:.1f}, interaction "
                  f"{inter:.1f} = two-body {two:.1f} + many-body {inter - two:.1f} kJ/mol; found "
                  f"{d['times_found_within_0.1kJ']}x", flush=True)
    w.close()
    (OUT / f"{A['prefix']}clusters_aimnet.json").write_text(json.dumps(rec, indent=2))


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
