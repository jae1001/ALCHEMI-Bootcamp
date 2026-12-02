"""Methanesulfonic acid (CH3SO3H) diagnostic, step 1 (ALCHEMI environment): AIMNet2+Coulomb+D3 minima of the
monomer and of dimers with 0, 1 and 2 acid-acid hydrogen bonds, from random placements, relaxed with the same
unrestrained FIRE2 -> L-BFGS protocol as the trimer study (engines.run_unrestrained, fmax 0.002 eV/A).

For each kept structure it records the AIMNet2 energy split (AIMNet2 short range / added Coulomb / D3, as in
decompose_energy.py) of the dimer, of each monomer frozen at its dimer geometry, and of the relaxed monomer, so
binding (relaxed monomers) and interaction (frozen monomers) energies can be compared term by term with DFT
(msa_dft.py). Writes msa_diag/structures.sdf and msa_diag/aimnet.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from scipy.spatial.transform import Rotation

WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK))
import engines as E  # noqa: E402
import pemion_lib as L  # noqa: E402
from pemion_lib import AIMNet2Wrapper, DFTD3ModelWrapper, PipelineGroup, PipelineModelWrapper, PipelineStep  # noqa: E402

OUT = WORK / "msa_diag"
EV = L.EV_TO_KJ
S = {"batch_size": 64, "fire_fmax": 0.02, "fire_steps": 2000, "final_fmax": 0.002, "final_steps": 10000,
     "refill_every": 10}
N_STARTS, SEED, HB_CUT = 256, 41_000_000, 2.2


def monomer():
    m = Chem.AddHs(Chem.MolFromSmiles("CS(=O)(=O)O"))
    AllChem.EmbedMolecule(m, randomSeed=SEED)
    return m


def hbonds(mol, pos, n1):
    """Acid H of one molecule within HB_CUT of an O of the other."""
    out = 0
    for a in mol.GetAtoms():
        if a.GetSymbol() == "H" and a.GetNeighbors()[0].GetSymbol() == "O":
            i = a.GetIdx()
            other = [o.GetIdx() for o in mol.GetAtoms() if o.GetSymbol() == "O" and (o.GetIdx() < n1) != (i < n1)]
            out += int(min(np.linalg.norm(pos[i] - pos[o]) for o in other) < HB_CUT)
    return out


def main():
    OUT.mkdir(exist_ok=True)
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
        "full": model,
    }

    def split(mol, pos):
        b = L.Batch.from_data_list([L.to_atomic_data(mol, pos, dev)])
        e = {k: float(L.evaluate_batch(mm, b)[0][0]) for k, mm in parts.items()}
        return {"full_eV": e["full"], "aimnet_short_range_eV": e["aim"], "coulomb_eV": e["aim+coul"] - e["aim"],
                "d3_eV": e["d3"]}

    mono = monomer()
    n1 = mono.GetNumAtoms()
    # relax the monomer (a few torsional starts of the acid H; keep the lowest)
    starts = []
    for k in range(8):
        c = Chem.Mol(mono)
        AllChem.EmbedMolecule(c, randomSeed=SEED + k)
        starts.append(c.GetConformer().GetPositions())
    datas = [L.to_atomic_data(mono, p, dev, simulation_id=j) for j, p in enumerate(starts)]
    res = E.run_unrestrained(model, datas, S, n1, dev)
    ok = [j for j in res if res[j][0] is not None]
    en, fm = E.evaluate(model, [mono] * len(ok), [res[j][0] for j in ok], S, dev)
    jbest = ok[int(np.argmin(en))]
    mono_pos = res[jbest][0]
    assert L.chemical_state(mono, mono_pos) == "intact"

    # dimers from random placements of two relaxed monomers
    dim = Chem.CombineMols(mono, mono)
    rng = np.random.default_rng(SEED)
    c0 = mono_pos - mono_pos.mean(0)
    starts = []
    while len(starts) < N_STARTS:
        a = Rotation.random(random_state=rng).apply(c0)
        b = Rotation.random(random_state=rng).apply(c0)
        v = rng.normal(size=3)
        b = b + v / np.linalg.norm(v) * rng.uniform(3.5, 5.5)
        p = np.vstack([a, b])
        if np.linalg.norm(a[:, None] - b[None], axis=-1).min() > 1.6:
            starts.append(p)
    datas = [L.to_atomic_data(dim, p, dev, simulation_id=j) for j, p in enumerate(starts)]
    res = E.run_unrestrained(model, datas, S, 2 * n1, dev)
    ok = [j for j in res if res[j][0] is not None]
    en, fm = E.evaluate(model, [dim] * len(ok), [res[j][0] for j in ok], S, dev)
    found = []
    for j, e, f in zip(ok, en, fm):
        p = res[j][0]
        if f > S["final_fmax"] or L.chemical_state(dim, p) != "intact":
            continue
        com = np.linalg.norm(p[:n1].mean(0) - p[n1:].mean(0))
        found.append({"start": j, "energy_eV": e, "fmax": f, "hb": hbonds(dim, p, n1), "com_A": com, "pos": p})
    found.sort(key=lambda r: r["energy_eV"])
    print(f"{len(found)}/{N_STARTS} dimer starts converged and intact; H-bond counts:",
          {h: sum(r['hb'] == h for r in found) for h in sorted({r['hb'] for r in found})})

    keep = {}
    for r in found:                                         # lowest minimum per H-bond count
        keep.setdefault(r["hb"], r)
    e_mono = split(mono, mono_pos)
    rec = {"label": "methanesulfonic acid diagnostic; AIMNet2+Coulomb+D3 (pemion_lib.build_model), gas phase",
           "settings": {**S, "n_starts": N_STARTS, "seed": SEED, "hbond_cut_A": HB_CUT},
           "monomer": {"name": "msa_monomer", **e_mono}, "dimers": []}
    w = Chem.SDWriter(str(OUT / "structures.sdf"))
    w.write(E.to_mol(mono, mono_pos, "msa_monomer", {"energy_eV": e_mono["full_eV"]}))
    for h, r in sorted(keep.items()):
        name = f"msa_dimer_hb{h}"
        p = r["pos"]
        d = {"name": name, "hbonds": h, "com_distance_A": round(float(r["com_A"]), 3),
             "times_found_within_0.1kJ": sum(abs(x["energy_eV"] - r["energy_eV"]) * EV < 0.1 for x in found),
             **split(dim, p), "frozen_A": split(mono, p[:n1]), "frozen_B": split(mono, p[n1:])}
        for k in ("full_eV", "aimnet_short_range_eV", "coulomb_eV", "d3_eV"):
            d[f"binding_{k[:-3]}_kJ"] = (d[k] - 2 * e_mono[k]) * EV
            d[f"interaction_{k[:-3]}_kJ"] = (d[k] - d["frozen_A"][k] - d["frozen_B"][k]) * EV
        rec["dimers"].append(d)
        w.write(E.to_mol(dim, p, name, {"energy_eV": d["full_eV"], "hbonds": h}))
        print(f"{name}: binding {d['binding_full_kJ']:.1f} kJ/mol (short range {d['binding_aimnet_short_range_kJ']:.1f}, "
              f"Coulomb {d['binding_coulomb_kJ']:.1f}, D3 {d['binding_d3_kJ']:.1f}); found {d['times_found_within_0.1kJ']}x")
    w.close()
    (OUT / "aimnet.json").write_text(json.dumps(rec, indent=2))


if __name__ == "__main__":
    torch.manual_seed(0)
    main()
