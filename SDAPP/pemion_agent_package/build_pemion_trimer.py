#!/usr/bin/env python3
"""Build a specified sPPB-type Pemion-family trimer, not a commercial HNN8 identity.

RDKit is used for chemical graphs, symmetry checks and optional 3D seed generation.
This script does not run ALCHEMI or produce validated conformational energies.
See Pemion_trimer_ALCHEMI_agent_guideline.md for the scientific protocol.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
from pathlib import Path

from rdkit import Chem, rdBase
from rdkit.Chem import AllChem, Draw, rdMolDescriptors


def unlabelled(mol):
    m = Chem.Mol(mol)
    for atom in m.GetAtoms():
        atom.SetAtomMapNum(0)
    return m


def identity(mol):
    return Chem.MolToSmiles(unlabelled(mol), canonical=True, isomericSmiles=True)


def canonical_correspondence(raw, representative):
    # Canonical traversal avoids combinatorial substructure matching of the
    # many equivalent acid oxygens and pendant-ring atoms in this large graph.
    a,b=unlabelled(raw),unlabelled(representative)
    assert Chem.MolToSmiles(a,canonical=True)==Chem.MolToSmiles(b,canonical=True)
    ao=json.loads(a.GetProp('_smilesAtomOutputOrder'))
    bo=json.loads(b.GetProp('_smilesAtomOutputOrder'))
    result=[-1]*a.GetNumAtoms()
    for i,j in zip(ao,bo): result[i]=j
    assert sorted(result)==list(range(a.GetNumAtoms()))
    for bond in a.GetBonds():
        mapped=b.GetBondBetweenAtoms(result[bond.GetBeginAtomIdx()],
                                    result[bond.GetEndAtomIdx()])
        assert mapped is not None and mapped.GetBondType()==bond.GetBondType()
    return result


def build(word: str):
    """word = (U1L,U1R,U2L,U2R,U3L,U3R), each p or m.

    A cycloaddition-derived ring has local positions 0..5:
    0=sulfophenyl; 1=central phenylene; 2=phenyl; 3=sulfophenyl;
    external attachment=4 for p, 5 for m; remaining position=H.
    All sulfonic groups are neutral SO3H. Two terminal phenyl caps.
    """
    if len(word) != 6 or any(c not in 'pm' for c in word):
        raise ValueError('Expected six characters from {p,m}.')
    rw = Chem.RWMol()
    rings = {}
    labels = {}

    def atom(symbol, label, aromatic=False):
        a = Chem.Atom(symbol)
        a.SetIsAromatic(aromatic)
        i = rw.AddAtom(a)
        rw.GetAtomWithIdx(i).SetAtomMapNum(i + 1)
        labels[i + 1] = label
        return i

    def ring(name):
        ids = [atom('C', f'{name}.{j+1}', True) for j in range(6)]
        for j in range(6):
            rw.AddBond(ids[j], ids[(j + 1) % 6], Chem.BondType.AROMATIC)
        rings[name] = ids
        return ids

    def link(a, b):
        rw.AddBond(a, b, Chem.BondType.SINGLE)

    def sulfo(c, name):
        s = atom('S', name + '.S')
        link(c, s)
        for j in range(2):
            o = atom('O', f'{name}.O{j+1}')
            rw.AddBond(s, o, Chem.BondType.DOUBLE)
        oh = atom('O', name + '.OH')
        link(s, oh)

    units = []
    sites = []
    for u in range(3):
        centre = ring(f'U{u+1}.C')
        ends = []
        for side, centre_pos in [('L', 0), ('R', 3)]:
            name = f'U{u+1}.{side}'
            a = ring(name)
            link(centre[centre_pos], a[1])
            for pos, sulf in [(0, True), (2, False), (3, True)]:
                pend = ring(f'{name}.P{pos+1}')
                link(a[pos], pend[0])
                if sulf:
                    sulfo(pend[3], f'{name}.P{pos+1}.acid')
            state = word[2*u + (side == 'R')]
            external_pos = 4 if state == 'p' else 5
            ends.append((a, external_pos))
            sites.append(dict(name=name, state=state,
                              ring_maps=[i+1 for i in a],
                              internal_map=a[1]+1,
                              external_map=a[external_pos]+1))
        units.append(dict(centre=centre, left=ends[0], right=ends[1]))

    bridges = []
    for b in range(2):
        bl = ring(f'B{b+1}.L')
        br = ring(f'B{b+1}.R')
        left, lp = units[b]['right']
        right, rp = units[b+1]['left']
        link(left[lp], bl[0])
        link(bl[3], br[0])
        link(br[3], right[rp])
        # Atom quartets are local to the original graph and use stable atom maps.
        quartets = [
            [left[(lp-1) % 6], left[lp], bl[0], bl[1]],
            [bl[2], bl[3], br[0], br[1]],
            [br[2], br[3], right[rp], right[(rp+1) % 6]],
        ]
        bridges.append(dict(name=f'bridge_{b+1}',
                            torsion_maps=[[i+1 for i in q] for q in quartets],
                            core_ring_names=[f'U{b+1}.R',f'B{b+1}.L',
                                             f'B{b+1}.R',f'U{b+2}.L']))

    cap_l = ring('cap.L')
    cap_r = ring('cap.R')
    a, p = units[0]['left']; link(cap_l[0], a[p])
    a, p = units[-1]['right']; link(a[p], cap_r[0])
    m = rw.GetMol()
    Chem.SanitizeMol(m)
    h = Chem.AddHs(m)
    for a in h.GetAtoms():
        if not a.GetAtomMapNum():
            a.SetAtomMapNum(10000 + a.GetIdx())
    backbone_names = ['cap.L']
    for u in range(3):
        backbone_names.extend([f'U{u+1}.L',f'U{u+1}.C',f'U{u+1}.R'])
        if u < 2:
            backbone_names.extend([f'B{u+1}.L',f'B{u+1}.R'])
    backbone_names.append('cap.R')
    backbone_atoms = {i for name in backbone_names for i in rings[name]}
    backbone_bonds = [[b.GetBeginAtomIdx()+1,b.GetEndAtomIdx()+1]
                      for b in m.GetBonds()
                      if not b.IsInRing() and b.GetBeginAtomIdx() in backbone_atoms
                      and b.GetEndAtomIdx() in backbone_atoms]
    meta = dict(word=word, canonical_smiles=identity(m),
                mapped_smiles=Chem.MolToSmiles(m),
                formula=rdMolDescriptors.CalcMolFormula(m),
                charge=Chem.GetFormalCharge(m), multiplicity=1,
                heavy_atoms=m.GetNumAtoms(), total_atoms=h.GetNumAtoms(),
                acid_groups=12, sites=sites, bridges=bridges,
                backbone_bonds=backbone_bonds, atom_labels=labels,
                backbone_ring_names=backbone_names,
                ring_atom_maps={k:[i+1 for i in v] for k,v in rings.items()})
    validate(m, meta)
    return m, meta


def validate(m, meta):
    assert len(Chem.GetMolFrags(m)) == 1
    assert Chem.GetFormalCharge(m) == 0
    assert sum(a.GetSymbol() == 'S' for a in m.GetAtoms()) == 12
    assert sum(a.GetSymbol() == 'O' for a in m.GetAtoms()) == 36
    assert len(meta['backbone_bonds']) == 14
    assert len({a.GetAtomMapNum() for a in m.GetAtoms()}) == m.GetNumAtoms()
    for site in meta['sites']:
        # The shortest path between two atoms of a single aromatic ring is local.
        d = len(Chem.GetShortestPath(m,site['internal_map']-1,
                                    site['external_map']-1)) - 1
        assert d == (3 if site['state'] == 'p' else 2)
    for bridge in meta['bridges']:
        for quartet in bridge['torsion_maps']:
            ids = [i-1 for i in quartet]
            assert len(set(ids)) == 4
            assert all(m.GetBondBetweenAtoms(ids[j],ids[j+1]) for j in range(3))
            assert not m.GetBondBetweenAtoms(ids[1],ids[2]).IsInRing()


def draw_model(m, meta, path):
    shown = unlabelled(m)
    AllChem.Compute2DCoords(shown)
    opts = Draw.MolDrawOptions()
    opts.bondLineWidth = 2
    opts.legendFontSize = 22
    opts.fixedFontSize = 14
    active = meta['bridges'][0]['torsion_maps']
    bonds = [shown.GetBondBetweenAtoms(q[1]-1,q[2]-1).GetIdx() for q in active]
    colours = {b:c for b,c in zip(bonds,[(0.85,0.20,0.20),(0.15,0.55,0.85),(0.20,0.65,0.35)])}
    drawer = Draw.MolDraw2DCairo(2200,1000)
    drawer.SetDrawOptions(opts)
    drawer.DrawMolecule(shown, highlightAtoms=[], highlightBonds=bonds, highlightBondColors=colours,
                        legend='Defined sPPB type trimer  |  ' + meta['word'] +
                        '  |  three highlighted bridge torsions  |  neutral acid form')
    drawer.FinishDrawing()
    path.write_bytes(drawer.GetDrawingText())


def write_seed(m, meta, out, random_seed=11030):
    h = Chem.AddHs(m)
    for a in h.GetAtoms():
        if not a.GetAtomMapNum():
            a.SetAtomMapNum(10000+a.GetIdx())
    params = AllChem.ETKDGv3()
    params.randomSeed = random_seed
    params.useRandomCoords = True
    params.numThreads = 1
    cid = AllChem.EmbedMolecule(h, params)
    status = dict(isomer=meta['word'], embedding_status=int(cid),
                  method='ETKDGv3', seed=random_seed,
                  energy_status='not evaluated with ALCHEMI or quantum chemistry')
    if cid >= 0:
        h.SetProp('_Name','research_model_'+meta['word']+'_initial_seed')
        h.SetProp('STATUS','ETKDG seed only; not a searched or validated minimum')
        Chem.MolToMolFile(h,str(out/(meta['word']+'_initial_seed.sdf')),forceV3000=True)
        Chem.MolToXYZFile(h,str(out/(meta['word']+'_initial_seed.xyz')))
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output',default='structures')
    ap.add_argument('--embed-example',action='store_true')
    args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    unique, by_word, mapping = {}, {}, []
    for bits in itertools.product('pm',repeat=6):
        word=''.join(bits)
        m,meta=build(word)
        key=meta['canonical_smiles']
        by_word[word]=key
        if key not in unique:
            uid=f'isomer_{len(unique)+1:02d}'
            meta['isomer_id']=uid
            meta['equivalent_words']=[]
            unique[key]=(m,meta)
        rep,rm=unique[key]
        rm['equivalent_words'].append(word)
        match=canonical_correspondence(m,rep)
        assert len(match)==m.GetNumAtoms()
        mapping.append(dict(word=word,isomer_id=rm['isomer_id'],
                            representative_word=rm['word'],
                            raw_to_representative_heavy_atom_maps=[i+1 for i in match]))
    # End-to-end symmetry is checked on actual graphs, not assumed from words.
    assert all(by_word[w]==by_word[w[::-1]] for w in by_word)
    assert len(set(x[1]['formula'] for x in unique.values()))==1
    assert len(unique)==36, f'Unexpected count for this defined model: {len(unique)}'
    writer=Chem.SDWriter(str(out/'constitutional_isomers_2d.sdf'))
    rows=[]
    for m,meta in unique.values():
        AllChem.Compute2DCoords(m)
        m.SetProp('_Name',meta['isomer_id']+'_'+meta['word'])
        m.SetProp('MODEL','Defined sPPB type research trimer, not certified commercial HNN8')
        m.SetProp('STATUS','Chemical graph and 2D coordinates only; no conformer ranking')
        m.SetProp('REGIO_WORD',meta['word'])
        writer.write(m)
        (out/(meta['isomer_id']+'.json')).write_text(json.dumps(meta,indent=2)+'\n')
        rows.append(dict(isomer_id=meta['isomer_id'],word=meta['word'],
                         equivalent_words=';'.join(meta['equivalent_words']),
                         formal_degeneracy=len(meta['equivalent_words']),
                         formula=meta['formula'],heavy_atoms=meta['heavy_atoms'],
                         total_atoms=meta['total_atoms'],charge=meta['charge'],
                         canonical_smiles=meta['canonical_smiles']))
    writer.close()
    with (out/'isomers.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'all_64_assignments.json').write_text(json.dumps(mapping,indent=2)+'\n')
    example,em=build('pppppp')
    draw_model(example,em,out/'trimer_structure.png')
    summary=dict(model='sPPB type Pemion-family neutral acid trimer',
                 commercial_identity='not asserted',n_repeat_blocks=3,
                 raw_regio_assignments=64,unique_constitutional_graphs=len(unique),
                 formula=em['formula'],heavy_atoms=em['heavy_atoms'],
                 atoms_with_hydrogens=em['total_atoms'],acid_groups=12,
                 backbone_inter_ring_rotors=14,
                 targeted_torsions_per_bridge=3,available_biphenyl_bridges=2,
                 geometry_optimisation='not performed',
                 conformational_search='not performed',
                 rdkit_version=rdBase.rdkitVersion)
    if args.embed_example:
        summary['example_seed']=write_seed(example,em,out)
    (out/'construction_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    spec=dict(summary)
    spec.update(end_caps='two phenyl caps',protonation='12 neutral SO3H groups',
                charge=0,multiplicity=1,pbc=[False,False,False],solvent=None,
                constitutional_weights=None,
                word_order=['U1L','U1R','U2L','U2R','U3L','U3R'],
                primary_chart='bridge_1',secondary_chart='bridge_2',
                ring_position_rules_1_based={
                    '1':'para_sulfophenyl','2':'central_phenylene','3':'phenyl',
                    '4':'para_sulfophenyl','5':'external_if_p_else_H',
                    '6':'external_if_m_else_H'},
                sources=['https://doi.org/10.1021/jacs.5b07865',
                         'https://doi.org/10.1002/anie.201703916'],
                scope='Constructed research model; selected 3-CV search in a fully flexible trimer')
    (out/'model_spec.json').write_text(json.dumps(spec,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
