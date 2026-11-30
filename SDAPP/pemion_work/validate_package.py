#!/usr/bin/env python3
"""Check chemical graph inventory, map correspondence and optional 3D seed."""
import csv
import json
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from build_pemion_trimer import build, identity, validate


def main():
    root=Path(__file__).resolve().parent
    p=root/'structures'
    rows=list(csv.DictReader((p/'isomers.csv').open()))
    assert len(rows)==36
    assert sum(int(r['formal_degeneracy']) for r in rows)==64
    assert sum(int(r['formal_degeneracy'])==1 for r in rows)==8
    supplier=Chem.SDMolSupplier(str(p/'constitutional_isomers_2d.sdf'),removeHs=False)
    mols=list(supplier)
    assert len(mols)==36 and all(m is not None for m in mols)
    canon=set()
    for m,r in zip(mols,rows):
        meta=json.loads((p/(r['isomer_id']+'.json')).read_text())
        validate(m,meta)
        assert identity(m)==r['canonical_smiles']
        assert rdMolDescriptors.CalcMolFormula(m)=='C198H134O36S12'
        assert Chem.AddHs(m).GetNumAtoms()==380
        canon.add(identity(m))
        maps={a.GetAtomMapNum():a.GetIdx() for a in m.GetAtoms()}
        for bridge in meta['bridges']:
            for quartet in bridge['torsion_maps']:
                ids=[maps[x] for x in quartet]
                assert all(m.GetBondBetweenAtoms(ids[j],ids[j+1]) for j in range(3))
    assert len(canon)==36
    equiv=json.loads((p/'all_64_assignments.json').read_text())
    rep_by_id={r['isomer_id']:m for r,m in zip(rows,mols)}
    for item in equiv:
        raw,_=build(item['word'])
        rep=rep_by_id[item['isomer_id']]
        perm=[x-1 for x in item['raw_to_representative_heavy_atom_maps']]
        assert sorted(perm)==list(range(246))
        for b in raw.GetBonds():
            mb=rep.GetBondBetweenAtoms(perm[b.GetBeginAtomIdx()],perm[b.GetEndAtomIdx()])
            assert mb is not None and mb.GetBondType()==b.GetBondType()
    report={'passed':True,'constitutional_graphs':36,'raw_assignments':64,
            'palindromic_assignments':8,'roundtrip_sdf_identity':'passed',
            'formula_charge_and_connectivity':'passed',
            'torsion_atom_mapping':'passed','all_assignment_correspondences':'passed',
            'alchemi_execution_test':'not run','energy_validation':'not run'}
    seed=p/'pppppp_initial_seed.sdf'
    if seed.exists():
        s=Chem.MolFromMolFile(str(seed),removeHs=False)
        assert s is not None and s.GetNumAtoms()==380
        xyz=s.GetConformer().GetPositions()
        assert s.GetConformer().Is3D() and np.isfinite(xyz).all()
        assert len({a.GetAtomMapNum() for a in s.GetAtoms()})==380
        assert identity(Chem.RemoveHs(s))==rows[0]['canonical_smiles']
        report['example_3d_seed']='finite 3D coordinates and graph identity passed; not minimised'
    (root/'validation_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
