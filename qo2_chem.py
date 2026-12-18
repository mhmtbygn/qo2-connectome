"""Chemical-generalisation splits of the existing RHF/STO-3G test predictions (no refitting).

Bonds are perceived from the reference geometries with RDKit (rdDetermineBonds, neutral
charge). For every development and test molecule the Bemis-Murcko scaffold and the
connectivity block of the InChIKey are computed. Test molecules are then grouped as
acyclic, scaffold seen in development, novel scaffold, or unresolved, and by element
content (F, N, O). Errors are read from qo2_results/test_metrics.csv.gz.
usage: python qo2_chem.py   (needs rdkit)
"""
import os, sys, json, pickle
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pandas as pd

CACHE = Path(os.environ.get('QO2_CACHE', HERE.parent / 'cache'))
OUT = HERE / 'qo2_results' / 'chemistry'


def perceive(z, r):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdDetermineBonds
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog('rdApp.*')
    xyz = f'{len(z)}\n\n' + '\n'.join(f'{a} {x:.6f} {y:.6f} {w:.6f}' for a, (x, y, w) in zip(z, r))
    try:
        m = Chem.MolFromXYZBlock(xyz)
        rdDetermineBonds.DetermineBonds(m, charge=0)
        Chem.SanitizeMol(m)
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.RemoveHs(m))
        key = Chem.MolToInchiKey(m)
        return scaf, key.split('-')[0], key
    except Exception:
        return None, None, None


def formula(z):
    return ''.join(f'{e}{z.count(e)}' for e in 'CNOFH' if z.count(e))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.load(open(HERE / 'qo2_manifest.json'))
    rows9 = {r[0]: r for r in pickle.load(open(CACHE / 'qm9_rows.pkl', 'rb'))}
    rows7 = {r[0]: r for r in pickle.load(open(CACHE / 'qm7_rows.pkl', 'rb'))}
    recs = []
    for s in ['dev', 't8', 't9', 'q7']:
        src = rows7 if s == 'q7' else rows9
        for i in man[s]:
            z, r = src[i][1], src[i][2]
            scaf, conn, key = perceive(z, r)
            recs.append(dict(set=s, id=i, formula=formula(z), scaffold=scaf, connectivity=conn, inchikey=key,
                             hasF='F' in z, hasN='N' in z, hasO='O' in z, heavy=sum(a != 'H' for a in z)))
    C = pd.DataFrame(recs)
    C.to_csv(OUT / 'structures.csv', index=False)
    dev = C[C.set == 'dev']
    dev_scaf = set(dev.scaffold.dropna()) - {''}
    dev_conn = set(dev.connectivity.dropna()); dev_key = set(dev.inchikey.dropna())
    T = C[C.set != 'dev'].copy()

    def cat(r):
        if r.scaffold is None or (isinstance(r.scaffold, float) and np.isnan(r.scaffold)):
            return 'unresolved'
        if r.scaffold == '':
            return 'acyclic'
        return 'scaffold_in_dev' if r.scaffold in dev_scaf else 'novel_scaffold'
    T['scaffold_class'] = T.apply(cat, axis=1)
    T['conn_in_dev'] = T.connectivity.isin(dev_conn)
    T['key_in_dev'] = T.inchikey.isin(dev_key)
    M = pd.read_csv(HERE / 'qo2_results' / 'test_metrics.csv.gz')
    M = M[M.model.isin(['two_build', 'legacy78', 'omni44', 'qo2d', 'qo2'])]
    M = M.merge(T[['set', 'id', 'scaffold_class', 'conn_in_dev', 'key_in_dev', 'hasF', 'hasN', 'hasO']], on=['set', 'id'])
    agg = dict(n=('id', 'size'), gap_mae=('gap_ae', 'mean'), gap_bias=('gap_err', 'mean'), density=('density', 'mean'), fock=('matrix', 'mean'))
    out = []
    for col in ['scaffold_class', 'conn_in_dev', 'hasF', 'hasN', 'hasO']:
        g = M.groupby(['set', col, 'model']).agg(**agg).reset_index().rename(columns={col: 'level'})
        g.insert(1, 'split', col); out.append(g)
    S = pd.concat(out); S['level'] = S.level.astype(str)
    S.to_csv(OUT / 'generalisation.csv', index=False)
    counts = dict(dev_unresolved=int(dev.scaffold.isna().sum()), dev_scaffolds=len(dev_scaf),
                  dev_with_F=int(dev.hasF.sum()), dev_n=len(dev),
                  test_classes=T.groupby(['set', 'scaffold_class']).size().unstack(fill_value=0).to_dict(),
                  test_with_F=T.groupby('set').hasF.sum().to_dict(),
                  q7_conn_in_dev=int(T[T.set == 'q7'].conn_in_dev.sum()), q7_key_in_dev=int(T[T.set == 'q7'].key_in_dev.sum()),
                  qm9_conn_in_dev=int(T[T.set != 'q7'].conn_in_dev.sum()))
    json.dump(counts, open(OUT / 'counts.json', 'w'), indent=1, default=str)
    print(json.dumps(counts, indent=1, default=str))
    print(S[S.model.isin(['qo2', 'omni44', 'two_build'])].to_string())


if __name__ == '__main__':
    main()
