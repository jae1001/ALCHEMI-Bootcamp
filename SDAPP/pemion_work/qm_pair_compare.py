"""Per isomer: E(basin-hopping lowest) - E(rounds 1+2 lowest) from the qm/<word>_{r12,bh}_B0000_<basis>.json single
points vs AIMNet2+Coulomb+D3; writes qm/<word>_pair_comparison.json for every isomer with at least one complete pair.
Run from pemion_work in .qm-venv."""
import json
from pathlib import Path

q = Path("qm")
H, EV = 2625.499639, 96.48533212          # kJ/mol per hartree, per eV
for word in ("pppppp", "mmmmmm", "pmpmpm"):
    out = {"label": f"sPPB_type_research_trimer; {word}, E(basin-hopping lowest) - E(rounds 1+2 lowest), kJ/mol; "
                    "single points at the AIMNet2+Coulomb+D3 geometries, wB97M-D3(BJ), gas phase"}
    for basis in ("def2-svp", "def2-tzvp"):
        # one rounds 1+2 and one basin-hopping structure per isomer; the basin id differs when the lowest basin was
        # an artefact (pppppp: B0000 has two H 0.29 A apart, kept as pppppp_bhartefact_B0000, so B0004 is used)
        ra, rb = (sorted(q.glob(f"{word}_{t}_B[0-9][0-9][0-9][0-9]_{basis}.json")) for t in ("r12", "bh"))
        a, b = (ra[0] if len(ra) == 1 else None), (rb[0] if len(rb) == 1 else None)
        if a and b:
            out[f"structures_{basis}"] = [a.stem, b.stem]
            a, b = json.loads(a.read_text()), json.loads(b.read_text())
            out[f"dE_{basis}_kJ_mol"] = (b["e_tot_hartree"] - a["e_tot_hartree"]) * H
            out[f"dE_{basis}_dispersion_kJ_mol"] = (b["dispersion_hartree"] - a["dispersion_hartree"]) * H
            out[f"{basis}_converged"] = [a["converged"], b["converged"]]
            out[f"{basis}_overlap_eigenvectors_removed"] = [a.get("overlap_eigenvectors_removed"),
                                                            b.get("overlap_eigenvectors_removed")]
            out["dE_AIMNet2_Coulomb_D3_kJ_mol"] = (b["aimnet_energy_eV"] - a["aimnet_energy_eV"]) * EV
    if len(out) > 1:
        (q / f"{word}_pair_comparison.json").write_text(json.dumps(out, indent=2))
        print(word, {k: (round(v, 1) if isinstance(v, float) else v) for k, v in out.items() if k != "label"})
