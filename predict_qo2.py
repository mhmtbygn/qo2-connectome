"""QO2 prediction for one neutral closed-shell molecule (H, C, N, O, F) from an XYZ file or SMILES.

usage: python predict_qo2.py --xyz molecule.xyz [--basis sto-3g|def2-svp] [--out prediction.npz]
       python predict_qo2.py --smiles "CCO"        (one RDKit/UFF geometry; may differ from a database geometry)
Two Fock builds are computed with PySCF from the MINAO guess; the model then returns the predicted
Fock operator and density (Loewdin-orthogonal AO basis), the AO density and the HOMO-LUMO gap.
The output is an unconverged RHF estimate, not an SCF solution. Coordinates in angstrom.
"""
import os, sys
for _k in ['OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[_k] = '1'
import argparse
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np

WEIGHTS = {'sto-3g': HERE / 'qo2_weights.npz', 'def2-svp': HERE / 'qo2_results' / 'basis' / 'weights_rhf_def2-svp.npz'}


def read_xyz(path, p):
    lines = Path(path).read_text().splitlines()
    rows = [s.split() for s in lines[2:] if s.strip()]
    if len(rows) != int(lines[0]) or any(len(x) != 4 for x in rows):
        p.error('expected one XYZ geometry')
    return [x[0] for x in rows], np.array([x[1:] for x in rows], float)


def from_smiles(smi, p):
    from rdkit import Chem
    from rdkit.Chem import AllChem
    m = Chem.MolFromSmiles(smi)
    if m is None or Chem.GetFormalCharge(m) or any(a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        p.error('expected a neutral singlet')
    m = Chem.AddHs(m)
    if AllChem.EmbedMolecule(m, randomSeed=83) != 0 or AllChem.UFFOptimizeMolecule(m, maxIters=1000) != 0:
        p.error('geometry generation failed')
    return [a.GetSymbol() for a in m.GetAtoms()], m.GetConformer().GetPositions()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--xyz', type=Path); g.add_argument('--smiles')
    p.add_argument('--basis', default='sto-3g', choices=list(WEIGHTS))
    p.add_argument('--out', default='prediction.npz')
    a = p.parse_args()
    z, r = read_xyz(a.xyz, p) if a.xyz else from_smiles(a.smiles, p)
    if not set(z) <= set('HCNOF') or not np.isfinite(r).all():
        p.error('unsupported element or coordinates')
    if sum(dict(H=1, C=6, N=7, O=8, F=9)[x] for x in z) % 2:
        p.error('odd electron count')
    import qo2_engine as qe
    import qo2_model as qm
    from omni import dictionary
    c = np.load(WEIGHTS[a.basis])['qo2']
    mf, X, Y, n, ids = qe.setup(''.join(z), r, a.basis)
    A, B = qe.two_builds(mf, X, n)
    e, u = np.linalg.eigh(qm.sym(B))
    M = u.T @ dictionary(A, B, ids, ''.join(z), r, n) @ u
    F, D = qm.predict(e, M, n, c)
    Fo, Do = u @ F @ u.T, u @ D @ u.T
    w = np.linalg.eigvalsh(F)
    gap = (w[n] - w[n - 1]) * qm.EV
    np.savez(a.out, F=Fo, D=Do, D_ao=X @ Do @ X, z=np.array(z), r=r, gap_eV=gap, basis=a.basis)
    print(f'QO2/{a.basis} gap {gap:.3f} eV (unconverged RHF estimate); saved {a.out}')


if __name__ == '__main__':
    main()
