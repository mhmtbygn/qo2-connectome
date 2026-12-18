"""Single-geometry calculation. Neutral closed shells only."""

from sector import *
import argparse


def geometry(src):
    if src.endswith(".xyz"):
        lines = Path(src).read_text().splitlines()
        atoms = [line.split() for line in lines[2 : 2 + int(lines[0])]]
        assert len(atoms) == int(lines[0])
        return [a[0] for a in atoms], np.array([a[1:4] for a in atoms], float)
    from rdkit import Chem
    from rdkit.Chem import AllChem

    m = (
        Chem.MolFromMolFile(src, removeHs=False)
        if src.endswith(".sdf")
        else Chem.MolFromSmiles(src)
    )
    if (
        m is None
        or Chem.GetFormalCharge(m)
        or any(a.GetNumRadicalElectrons() for a in m.GetAtoms())
    ):
        raise ValueError("Expect neutral closed shell")
    m = Chem.AddHs(m, addCoords=True)
    if not m.GetNumConformers() or not m.GetConformer().Is3D():
        if AllChem.EmbedMolecule(m, randomSeed=71) != 0:
            raise ValueError("Embedding failed")
        AllChem.UFFOptimizeMolecule(m)
    return [a.GetSymbol() for a in m.GetAtoms()], m.GetConformer().GetPositions()


def predict(z, r):
    if not set(z) <= set("HCNOF"):
        raise ValueError("Elements outside model")
    mf, X, Y, n = setup(z, r)
    A, B = steps(mf, X, n)
    ids = np.repeat(
        np.arange(len(z)), np.diff(mf.mol.aoslice_by_atom()[:, 2:], axis=1).ravel()
    )
    M = sectors(B, n, motifs(A, B, ids, z))
    F = B + np.einsum("i,ijk->jk", np.load("results/sector.npy"), M)
    gap, P = state(F, n)
    D = X @ P @ X
    H = X @ mf.get_fock(dm=D) @ X
    res = np.linalg.norm(H @ P - P @ H)
    reject = res > 0.25 or abs(P.trace() - 2 * n) > 1e-8 or sum(e != "H" for e in z) > 8
    E, k, ok, _ = solve(mf, None if reject else D)
    if not ok and not reject:
        reject = True
        mf, X, Y, n = setup(z, r)
        E, k, ok, _ = solve(mf, None)
    if not ok:
        raise RuntimeError("SCF failed")
    np.savez(
        "prediction.npz",
        Fao=Y @ F @ Y,
        Dao=D,
        S=Y @ Y,
        finalD=mf.make_rdm1(),
        finalF=mf.get_fock(),
        orbital_energies=mf.mo_energy,
        C=mf.mo_coeff,
    )
    return dict(
        estimated_gap_eV=gap,
        residual=res,
        fallback=bool(reject),
        final_E_Ha=E,
        cycles=int(k),
        final_gap_eV=(mf.mo_energy[n] - mf.mo_energy[n - 1]) * ev,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input")
    print(json.dumps(predict(*geometry(p.parse_args().input)), indent=2))
