---
name: aimnet2-wrapper-precision
description: nvalchemi 0.3.0 AIMNet2Wrapper casts the float64 atomic_shift to float32 (total energy on a ~0.03 eV grid for large molecules); fix and Coulomb cutoff caveat
metadata:
  node_type: memory
  type: project
  originSessionId: a459f86e-d04d-40e0-9de3-3fb61efcadaf
  modified: 2026-11-30T14:17:16.381Z
---

Found 2026-11-30 while qualifying the potential for the Pemion trimer study (SDAPP/pemion-trimer.ipynb, 380 atoms).

- `AIMNet2Wrapper.from_checkpoint` calls `raw_model.float()`, which casts the checkpoint's float64 `outputs.atomic_shift.shifts.weight` to float32. For a molecule of about -411,000 eV, the total then sits on a 0.031 eV grid, and rigid rotations moved it by up to 156 meV.
- Fix: restore that weight to float64 from the checkpoint (`dict(aim.named_modules())["model.outputs.atomic_shift"].shifts`), and sum the Coulomb term in float64 (subclass the course DirectCoulombAdapter, casting positions and partial_charges to double in adapt_input). Noise falls to about 0.04 meV, matching aimnet's own AIMNet2Calculator.
- The course Coulomb term (helpers agent04/agent08) is a hard-cutoff 1/r at 15 Å. On large molecules it gave force errors of 0.85 eV/Å. Use a cutoff larger than the molecule (all pairs), as the AIMNet2 reference does.
- The agent08 COO Coulomb adapter hits the "edge_ptr has no setter" error when its cutoff exceeds D3's; the agent04 MATRIX-format DirectCoulombAdapter does not.

**Why:** smaller molecules (the course lessons, the Nafion NEB work in [[jupyter-mcp-saving]]'s notebooks) hid this; energy differences of a few kJ/mol are meaningless without it.
**How to apply:** use the fixed pipeline for any AIMNet2 energy comparison on molecules above about 100 atoms, and recheck rotation noise after a Toolkit upgrade.
