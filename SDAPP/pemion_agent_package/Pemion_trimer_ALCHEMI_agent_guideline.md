# Pemion family trimer construction and conformational search with ALCHEMI

Prepared 30 November 2026. This is an implementation protocol for a scientific coding agent, with a tested molecular graph builder and explicit modelling assumptions. It does not report an ALCHEMI minimisation or a completed conformational search.

The task is to enumerate the para/meta constitutional isomers of a defined three-repeat oligomer, construct valid three-dimensional starting structures, minimise them, and search the coupled conformational landscape. The primary outputs are an auditable isomer inventory and a catalogue of distinct low-energy minima for each isomer.

## 1 Chemical model and scope

Use the published biphenyl-linked sulfo-phenylated polyphenylene, sPPB, as a chemically explicit Pemion-family research model [1,2]. Public descriptions distinguish this material from commercial HNN8 and do not identify a unique commercial microstructure [3]. Label every output `sPPB_type_research_trimer`; do not call it a certified reconstruction of HNN8.

The user authorised construction without supplying a molecular structure. The following choices make that construction reproducible; they are model definitions, not measurements of a commercial sample.

| Item | Defined baseline |
|---|---|
| Repeat count | Three bifunctional sulfo-phenylated blocks, U1, U2 and U3 |
| Inter-block spacers | Two 4,4-prime-biphenylene spacers, B1 and B2 |
| End groups | One terminal phenyl group at each end, equivalent to cutting the next biphenyl spacer at its central bond and hydrogen-terminating it |
| Sulfonation | Four specified pendant para-sulfonic-acid groups per block; twelve overall |
| Protonation | All twelve groups are SO3H; total formal charge zero; closed-shell singlet |
| Environment | Isolated molecule, no solvent, all periodic-boundary flags false |
| Composition | C198H134O36S12; 246 heavy atoms; 380 atoms including H |
| Constitutional variables | Six binary DA-derived connection choices, U1L, U1R, U2L, U2R, U3L and U3R |
| Main conformational coordinates | Three consecutive inter-ring dihedrals spanning a selected biphenyl bridge |

A full trimer has fourteen backbone inter-ring bonds, plus pendant-group degrees of freedom. The three selected dihedrals are collective variables, not a claim that the molecule has only three rotors. Leave the other backbone, pendant-phenyl and acid-group torsions mobile.

The dry neutral molecule is an intrinsic-conformation benchmark. Do not interpret its folded states as hydrated membrane conformations. Hydrated/deprotonated models are separate later calculations with explicit water, countercharge, proton bookkeeping and a validated potential.

### Explicit construction rules

Each U block contains a central para-disubstituted phenylene connected to two cycloaddition-derived aromatic rings, L and R. Number each L/R ring cyclically from 1 to 6. Attach groups as follows:

| Local ring position | Attachment |
|---|---|
| 1 | A phenyl bearing SO3H para to its attachment |
| 2 | The U block's central phenylene |
| 3 | An unsubstituted pendant phenyl |
| 4 | A second phenyl bearing SO3H para to its attachment |
| 5 | External spacer/end cap in the `p` state; H in the `m` state |
| 6 | External spacer/end cap in the `m` state; H in the `p` state |

The paths between the internal attachment at position 2 and the external attachment have three ring edges for para and two for meta. This changes connectivity while retaining formula and sulfonation pattern. It does not move an acid group to a different position on a pendant ring.

Use `build_pemion_trimer.py` as the authoritative implementation of this specified graph. The chemical construction is adapted from the precursor and polymer structures in [1,2]; the finite end caps and selected collective variables are choices made for this study.

## 2 Enumerate constitutional isomers before generating conformers

Enumerate all words in `{p,m}^6` in the order `(U1L,U1R,U2L,U2R,U3L,U3R)`. This gives 64 labelled assignments. Clear atom-map labels for identity comparison, canonicalise the chemical graph, and retain a mapping back to the original atom labels.

For the specified symmetric end caps, graph checks give **36 distinct constitutional graphs**. There are eight self-reversing words and twenty-eight reversal pairs: `(64 + 8)/2 = 36`. The supplied builder verifies the reduction on molecular graphs and validates a bond-preserving atom correspondence. Do not apply the same count to altered end groups, asymmetric protonation, isotopic labels or a different polymer architecture.

Keep all 36 graphs regardless of their computed minimum energies. Constitutional disorder is fixed by synthesis; conformational relaxation does not interconvert the para/meta graphs. The `formal_degeneracy` field records enumeration multiplicity, not an experimental probability.

The output `structures/all_64_assignments.json` records how each labelled word maps to its representative. Its atom mappings are essential when transferring a selected bridge or dihedral from a reversed assignment. A bridge that was B1 can become B2 under reversal. For local-environment comparisons, transform the requested site along with the graph; never silently change which chemical environment is being sampled.

Construction acceptance criteria:

- One connected component; correct aromatic valence and bond orders; no dummy atoms or residual alkyne/cyclopentadienone groups.
- Identical formula, atom count, formal charge, sulfonation count and end caps across the set.
- All six para/meta relations agree with the intended word.
- Each atom map is unique. Map-free graph identity survives SDF round trips.
- Every selected quartet contains four distinct atoms joined by three bonds; its middle bond is an inter-ring single bond.

Do not infer aromatic connectivity from an XYZ file. SDF and the graph manifest remain authoritative; XYZ is only an additional geometry export.

## 3 Coordinate definitions and atom mapping

For a bridge connecting `A_left - B_left - B_right - A_right`, define:

- phi1 around A_left to B_left;
- phi2 around B_left to B_right;
- phi3 around B_right to A_right.

The JSON manifest for each isomer supplies four stable atom-map identifiers for every torsion at both B1 and B2. Convert those identifiers into current local array indices when loading the molecule, then apply the correct graph offsets when forming an ALCHEMI batch. Never treat an atom map as an array index after reordering or adding hydrogens.

Represent all three angles on `[-pi, pi)`. Implement a differentiable signed `atan2` dihedral returning one three-component vector per molecule. Test its sign and periodicity against RDKit on known and randomly rotated geometries. Check finite-difference gradients, rigid-motion invariance and behaviour across the minus-pi/plus-pi seam. Use the full 2-pi period unless a graph-preserving symmetry and its coordinate transformation justify a reduction. A substituted phenyl ring does not automatically imply pi periodicity.

Use B1 as the initial coordinate chart for each representative. Include B2 in the manifest and evaluate it in the discovery trajectories. If B2 or a spectator torsion remains trapped, repeat the targeted search using the B2 chart or add a separate search over that slow coordinate. Three displayed coordinates do not establish equilibration of the remaining molecule.

## 4 Responsibilities of the agent and software interface

The agent makes scheduling and interpretation decisions; numerical functions perform chemistry and dynamics. Implement the following project functions. These names specify the proposed application interface; they are not claims about existing NVIDIA function names.

| Project function | Required contract |
|---|---|
| `enumerate_isomers()` | Return graph objects, canonical identities, atom mappings and complete provenance |
| `generate_seeds(isomer, settings)` | Return explicit-H geometries, source method, RNG seed, targeted angles and validation status |
| `evaluate_batch(geometries)` | Return physical energy in eV per molecule and Cartesian forces in eV/angstrom, with model identity |
| `minimise_batch(geometries, restraint)` | Return positions, physical and bias energies separately, maximum force, step count and exit reason |
| `search_isomer(isomer, round_id)` | Run independent seed families and retain all failures and recovered basins |
| `cluster_minima(isomer, geometries)` | Deduplicate only within the same graph and chemical state, preserving atom correspondences |
| `validate_candidates(candidates)` | Compare selected minima and strained structures against independent calculations |
| `report_results()` | Generate machine-readable results and a concise evidence-based report |

Use RDKit for graph construction, depiction and ETKDG seed generation [4]. Use ALCHEMI for batched energy/force evaluations and geometry relaxation, with its documented model-wrapper interface [5,6]. A custom potential needs an adapter; it is not automatically compatible because it previously ran through ASE.

Before implementation, record the installed `nvalchemi-toolkit` version, relevant module signatures, GPU, CUDA/PyTorch versions, model checkpoint identifier and checksum. The documentation consulted for this protocol describes version 0.3.0. Adapt to the installed version and run a two-molecule interface test before increasing batch size. Import failures must not trigger a silent substitution of a different energy model.

## 5 Select and qualify the potential

AIMNet2 through the documented wrapper is a candidate for the initial molecular screen, subject to verifying the actual checkpoint's C/H/O/S, charge-state and molecular-domain support [7]. A suitable existing polymer MLIP can be used through a tested custom wrapper. Do not use a crystalline-materials model by default merely because it accepts these elements.

Use one conservative energy model for minimisation and dynamics. Check that its reported forces match minus the energy gradient. Before a large search, evaluate a compact set spanning all-para, all-meta and mixed environments, folded and extended geometries, acid hydrogen bonds, and sterically crowded torsions.

Where quantum reference capability is available, compare representative geometries with one consistent dispersion-inclusive quantum-chemical method. Record the functional, basis, dispersion treatment, charge and environment. Where it is unavailable, label all energies as provisional screening results and export a reference-calculation queue. Successful optimisation is numerical evidence, not validation of the potential.

Do not append D3 or electrostatics to an MLIP without checking what its training target and deployed model already include. Track all energy components explicitly. Do not compare raw total energies from different Hamiltonians as a common ranking.

## 6 Generate diverse starting geometries

First run a pilot on `pppppp`, `mmmmmm` and the representative containing `pmpmpm`. Confirm the molecular interface, chemically intact trajectories and runtime before extending to all 36 graphs.

For each isomer in the production search, use three complementary seed families:

1. **128 ETKDGv3 seeds**, with independent recorded random seeds. Explicitly include H. If embedding is difficult, use random-coordinate starts or a fragment-based construction, recording which strategy succeeded. ETKDG torsion preferences are a proposal distribution and must not determine the final population.
2. **A 6 by 6 by 6 joint torsion grid** at `[-150,-90,-30,30,90,150]` degrees, applied to each of two structurally distinct spectator backgrounds. This gives 432 starts. Change all three target torsions jointly and verify the resulting angles. The second background should differ in other backbone and pendant/acid arrangements, not just by rigid rotation.
3. **256 scrambled Sobol triplets** on the three-dimensional torsion torus, divided between at least four spectator backgrounds. Store the Sobol scramble seed. Include targeted refinement near basins found by earlier rounds.

The initial total is 816 proposed starts per isomer, or 29,376 across the 36-graph model, before embedding failures and exact duplicate seeds. Allocate them in batches. This is a starting budget, not a guarantee of complete coverage.

Apply bond rotations by cutting the selected acyclic inter-ring bond and moving a connected fragment. Do not twist an aromatic ring internally. After a sequence of rotations, remeasure all three angles.

Reject or repair only geometrically impossible proposals. Record every rejection. Avoid a loose van der Waals clash filter that deletes genuine strained approaches or hydrogen-bonded structures. MMFF/UFF, if completely parameterised, may provide short clash-removal preconditioning; their energies must not discard candidates or set the final ranking. Keep a direct-MLIP subset to check for preconditioning bias.

## 7 Minimise and distinguish restraints from physical energies

For torsion-grid and Sobol seeds, first relax severe spectator clashes with a smooth periodic torsion restraint, for example

`V_bias = sum_j kappa_j * [1 - cos(phi_j - phi_target_j)]`.

The near-origin angular stiffness is kappa, expressed in eV per radian squared; radians are used internally. Start with kappa = 0.5 eV and adapt it only when needed. This is a proposed stabilisation setting to be tested in the pilot.

Then remove every torsion restraint and minimise the complete molecule. Start with fixed-cell FIRE2, switching to L-BFGS when useful [6]. Proposed numerical targets are:

| Stage | Maximum Cartesian force | Step budget |
|---|---:|---:|
| Initial relaxation | 0.02 eV/angstrom | 2,000 |
| Unbiased final minimum | 0.002 eV/angstrom | 10,000 |
| Tight check on reported leading structures | 0.001 eV/angstrom | Adaptive within declared budget |

Check force values separately for each molecule; an average over a batch is insufficient. A step limit is an unconverged exit, not a minimum. Reset optimiser history after changing positions, Hamiltonian or restraints. Never rank using physical energy plus a restraint.

Monitor non-finite values, atom clashes, abnormal bond lengths and loss of the defined chemical state. Acid proton transfer or bond rearrangement must be logged as a different microstate or reaction, not silently entered into the original conformer catalogue. Do not hide force spikes by permanent force clipping. Numerical rescue settings must be removed before accepting a minimum.

## 8 Cluster minima and extend the search

Deduplicate within an isomer and chemical state using graph-consistent heavy-atom RMSD, the periodic torsion vector, and acid-group orientations/hydrogen-bond patterns. Start with RMSD 0.35 angstrom and torsional differences 15 degrees as provisional tolerances, then test sensitivity. Equal energy alone does not establish identity. Preserve distinct acid-proton arrangements that heavy-atom RMSD would merge.

Permit only proper rotations in geometric alignment. Preserve mirror-related conformers as separate records; their degeneracy may be analysed later for an achiral environment. Use a bounded or symmetry-informed atom mapping to avoid factorial searches over equivalent pendant atoms. Keep the immutable atom-map identity alongside any permutation used for clustering.

For each recovered basin, save the lowest-energy converged structure, independent rediscovery count, provenance and local geometry descriptors. Retain the full numerical energy in eV and report relative molecular energies in kJ/mol using 1 eV = 96.48533212 kJ/mol. Do not divide a torsional barrier or conformer energy difference by atom count.

Search further with new Sobol backgrounds, basin-hopping proposals, or short enhanced-sampling trajectories. If several independent potential fits are available, disagreement can prioritise configurations for reference calculation, but it cannot certify accuracy or replace a minimum-force check.

### Optional ALCHEMI enhanced sampling

After the static pilot passes, use periodic three-dihedral metadynamics for discovery. ALCHEMI exposes differentiable collective variables and well-tempered metadynamics [8]. Proposed initial settings are 300 K, 0.25 fs time step, 20-degree hill widths, 0.25 kJ/mol initial hill height, bias factor 10, and hill deposition every 500 steps. Test timestep convergence and biased-force stability. Start with four walkers and 20 ps per walker; extend in measured blocks.

Keep a separate bias history for each constitutional isomer, chemical state and coordinate chart. Shared histories are permissible only among compatible walkers for that same target. Run independent replicas with independent histories for reproducibility. Do not allow a default shared-history object to mix different isomers in one batch. Do not exchange coordinates between different graph identities.

Quench saved frames with the bias removed and add the resulting minima to the catalogue. Treat these trajectories as structure discovery initially. Neither counts of quenched minima nor biased visitation frequencies are equilibrium populations.

## 9 Assess convergence and torsional coupling

Use an explicit stopping report, not a claim to have found every conformation. A reasonable initial operational criterion is:

- Three additional independent rounds of at least 128 fresh starts per isomer find no new minimum within 20 kJ/mol of the current minimum.
- The lowest energy improves by less than 0.1 kJ/mol during those rounds.
- The leading basins are recovered from at least three independent seeds and two distinct proposal families.
- Search histories show variation in spectator torsions and acid hydrogen bonds, not only in the three chosen coordinates.
- All accepted leading structures meet the numerical force and connectivity checks.

The 20 kJ/mol window is a reporting/search target, not a rigorous thermodynamic cutoff. Preserve higher-energy diagnostics and uncertainty. If budget expires first, report `search_incomplete` together with coverage and discovery curves.

To study coupling, perform targeted restrained minimisations around the recovered basins, using several spectator starts at each target triplet. Record the actual angles and the physical energy without the restraint. A finite restraint does not give an exact constrained energy; require a stated angular tolerance, for example 2 degrees, or implement a verified holonomic constraint solver. Label unresolved points and branch changes.

The resulting quantity is an approximate relaxed potential-energy landscape,

`E_s(phi1,phi2,phi3) = min_q E_s(phi1,phi2,phi3,q)`,

where q comprises all other degrees of freedom and the subscript s denotes a constitutional isomer. Multiple minima in q may exist; keep branch-resolved results as well as the lowest recovered branch.

Compare held-out prediction errors for additive one-torsion, pair-coupled and full three-coordinate periodic representations. Improvement beyond numerical and sampling error gives evidence for coupling. Do not infer a three-body term solely from a tilted two-dimensional plot. Use independent test triplets, not neighbouring frames randomly split from the same trajectory.

An equilibrium free-energy surface requires a separate converged sampling/reweighting analysis, including spectator equilibration. Report `E`, `F` and estimated populations as different quantities. If transition barriers are subsequently requested, refine paths and check saddle character; a peak on a coarse scan alone does not establish a transition state.

## 10 Handle constitutional disorder correctly

Report each isomer separately. Do not assign constitutional probabilities from Boltzmann factors of the relaxed minima: para/meta sequences are not an equilibrating conformational ensemble. A material average has the form

`<A> = sum_s w_s * <A>_s`,

where the synthesis-dependent weights w_s are supplied separately from the conformational average within each s.

The initial catalogue contains no experimental w_s. An independent 50:50 linkage model can be supplied as an explicitly hypothetical sensitivity calculation; its canonical weights would be enumeration multiplicity divided by 64. Do not present that assumption as measured Pemion sequence statistics. The earlier polymer study itself reports nontrivial regioisomer composition [1], which is a reason to preserve this distinction.

## 11 Data products and acceptance report

The agent must retain:

- `model_spec.json`: exact graph rules, chemistry assumptions, reference sources and end-cap convention.
- `isomers.csv` and one authoritative SDF/JSON graph per isomer, with all 64 assignment mappings.
- `seeds.parquet`: seed source, RNG seed, graph ID, target/actual torsions, background ID and failure state.
- `minima.sdf` and `minima.csv`: graph ID, conformer ID, physical energy, force residual, torsions, RMSD cluster and provenance.
- `search_history.parquet`: cumulative evaluations, independent discoveries, best energy and declared stopping criteria.
- `validation.csv`: reference comparisons, numerical checks and model limitations.
- `run_manifest.json`: software versions, checkpoint hashes, hardware, precision, units, settings and timings.
- A short report with isomer drawings, torsion-labelled structures, energy-versus-search-effort plots, coupling comparisons and unresolved points. Missing results must remain missing, never zero-filled or fabricated.

The initial package already provides the graph inventory and mapping files under `structures/`. The SDF there is two-dimensional and deliberately contains no energy ranking. If present, `pppppp_initial_seed.sdf` is an ETKDG starting geometry, not a validated minimum.

Use clear task states: `constructed`, `seeded`, `minimised_provisional`, `search_incomplete`, `search_criteria_met`, and `reference_validated`. Record missing quantum validation separately from search completion.

Declare a GPU/time budget before launching the production search. Begin with a small batch and adjust to memory availability. Checkpoint between batches; do not overwrite completed stages or restart valid work unnecessarily. If a model or GPU is unavailable, retain the constructed inputs and a precise dependency report. Never manufacture energies, conformers or convergence statistics.

## 12 Starter commands and implementation order

The tested graph construction can be reproduced with RDKit installed:

```bash
python build_pemion_trimer.py --output structures
```

To add one starting geometry for interface testing:

```bash
python build_pemion_trimer.py --output structures --embed-example
```

Implement and verify in this order: graph inventory; atom-map loading; differentiable torsions; model energy/force interface; single and batched minimisation agreement; joint seed generation; isomer-specific search; deduplication; convergence reporting. The remaining ALCHEMI orchestration is to be implemented against the installed toolkit, using the project contracts above. The supplied builder is not an ALCHEMI execution engine.

## Sources

1. Skalski, Britton, Peckham and Holdcroft, *Structurally-Defined, Sulfo-Phenylated, Oligophenylenes and Polyphenylenes*, JACS 137, 12223–12226 (2015). https://doi.org/10.1021/jacs.5b07865. Manufacturer-hosted primary paper: https://ionomr.com/wp-content/uploads/2018/12/jacs_sulfo_Pemion_5b07865.pdf.
2. Adamski et al., *Highly Stable, Low Gas Crossover, Proton-Conducting Phenylated Polyphenylenes*, Angew. Chem. Int. Ed. 56, 9058–9061 (2017). https://doi.org/10.1002/anie.201703916. Manufacturer-hosted primary paper: https://ionomr.com/wp-content/uploads/2018/12/Pemion_Adamski_et_al-2017-Angewandte_Chemie_International_Edition.pdf.
3. Park et al., *Sulfonated Diels–Alder Poly(Phenylene)s in Membrane Electrode Assemblies for Fuel Cells* (2025). https://doi.org/10.1002/aesr.202500224. Used to establish the limits of identifying commercial Pemion architecture from public descriptions.
4. RDKit documentation, graph handling and ETKDG: https://www.rdkit.org/docs/GettingStartedInPython.html.
5. NVIDIA ALCHEMI model interface: https://nvidia.github.io/nvalchemi-toolkit/userguide/models.html.
6. NVIDIA ALCHEMI optimisation: https://nvidia.github.io/nvalchemi-toolkit/userguide/dynamics_simulations.html.
7. NVIDIA AIMNet2 wrapper: https://nvidia.github.io/nvalchemi-toolkit/modules/generated/nvalchemi.models.aimnet2.AIMNet2Wrapper.html.
8. NVIDIA enhanced sampling: https://nvidia.github.io/nvalchemi-toolkit/userguide/enhanced_sampling.html.

All numerical search budgets, thresholds and acceptance criteria above are proposed starting settings for this study. They are not performance claims or validated universal constants.
