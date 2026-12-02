"""Update notebook step 9 on disk when the JupyterLab frontend is not reachable: put the mmmmmm def2-TZVP pair value
into the step 9 write-up table (replacing the 'running ...' placeholder) and re-execute only the step 9 results cell,
in a throwaway notebook with the notebook's kernel and working directory, copying its outputs back. Reload the
notebook from disk afterwards (File -> Reload Notebook from Disk). ALCHEMI environment, runtime.env sourced.

  python nb_update_step9.py            # value read from qm/mmmmmm_pair_comparison.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import nbformat
from nbclient import NotebookClient

WORK = Path(__file__).resolve().parent
NB = WORK.parent / "pemion-trimer.ipynb"
WRITEUP, RESULTS = "02926406-d49b-4464-8f35-70f321f8049b", "11ba6f8b-f05f-4a2d-b6f9-236fb8e890b1"


def main():
    nb = nbformat.read(NB, as_version=4)
    cell = {c.get("id"): c for c in nb.cells}
    comp = json.loads((WORK / "qm" / "mmmmmm_pair_comparison.json").read_text())
    if "dE_def2-tzvp_kJ_mol" in comp and all(comp.get("def2-tzvp_converged", [False])):
        value = f"**{comp['dE_def2-tzvp_kJ_mol']:+.1f}**".replace("-", "−")
    else:
        value = "**not converged (see qm/)**"
    md = cell[WRITEUP].source
    md, n = re.subn(r"\*\*running \(expected[^*]*\)\*\*", value, md)
    print(f"placeholder replaced: {n}; mmmmmm def2-TZVP = {value}")
    cell[WRITEUP].source = md

    tmp = nbformat.v4.new_notebook(metadata=nb.metadata)
    tmp.cells = [nbformat.v4.new_code_cell(cell[RESULTS].source)]
    NotebookClient(tmp, timeout=600, kernel_name=nb.metadata["kernelspec"]["name"],
                   resources={"metadata": {"path": str(NB.parent)}}).execute()
    errs = [o for o in tmp.cells[0].outputs if o.output_type == "error"]
    if errs:
        raise SystemExit(f"results cell failed: {errs[0].ename}: {errs[0].evalue}")
    cell[RESULTS].outputs, cell[RESULTS].execution_count = tmp.cells[0].outputs, None
    nbformat.write(nb, NB)
    print("notebook written")


if __name__ == "__main__":
    main()
