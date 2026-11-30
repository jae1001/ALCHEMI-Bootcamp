# Pemion trimer agent package

Start with **Pemion_trimer_ALCHEMI_agent_guideline.md**. Copy **Agent_start_prompt.txt** to the coding agent that has access to your ALCHEMI installation. **agent_config.yaml** contains proposed starting settings.

This package defines a published sPPB-type Pemion-family research trimer. It does not identify the exact commercial HNN8 microstructure. It contains three sulfo-phenylated blocks, two biphenyl spacers, phenyl end caps and twelve neutral SO3H groups. Its formula is C198H134O36S12, with 380 atoms including hydrogen.

The six para/meta connection choices give 64 labelled assignments and 36 graph-distinct isomers. The three chosen torsions span one biphenyl bridge; the rest of the molecule remains flexible. A second bridge is also mapped for follow-up exploration.

Included files:

- `build_pemion_trimer.py`: tested RDKit graph builder, enumerator and optional example 3D embedding.
- `validate_package.py` and `validation_report.json`: checks of graph identity, mapping and the optional initial geometry.
- `structures/constitutional_isomers_2d.sdf`: 36 molecular graphs with 2D coordinates.
- `structures/isomers.csv`: graph identifiers, formulas, canonical SMILES and enumeration multiplicities.
- `structures/isomer_*.json`: atom labels, mapped SMILES and torsion quartets.
- `structures/all_64_assignments.json`: mappings from every assignment to a unique representative.
- `structures/model_spec.json`: explicit chemistry and modelling assumptions.
- `structures/trimer_structure.png`: all-para model with the three target bonds highlighted.
- `structures/pppppp_initial_seed.sdf` and `.xyz`, when generated: one unminimised ETKDG seed for interface testing.

With RDKit installed, run:

```bash
python build_pemion_trimer.py --output structures --embed-example
python validate_package.py
```

The graph builder and validation checks were executed. ALCHEMI orchestration, minimisation, energy validation and conformational searching remain tasks for the interfaced agent. No numerical energies or conformational population claims are included.
