import numpy as np

def motifs(A, B, ids, z):
    U = B - A
    local = ids[:, None] == ids
    V = B * (~local)
    el = np.array(list(z))[ids]
    w = np.array([np.linalg.norm(V[ids == i]) for i in range(len(z))])[ids]
    W = w[:, None] + w

    def sym(M):
        return (M + M.T) / 2

    M = [U * local, U * (~local)]
    for e in "HCNOF":
        h = (el == e).astype(float)
        M.extend([U * local * h, U * (~local) * (h[:, None] + h)])
    # Split two-step paths by endpoints. Use the off-site part of the update.
    J = U * (~local)
    for R in (sym(V @ J), J @ J, sym(V @ (U * local)), U @ U):
        M.extend([R * local, R * (~local)])
    # Layer graph coupling and cubic paths
    M.extend(
        [
            U * W * local,
            U * W * (~local),
            V @ J @ V,
            sym(V @ V @ J),
            J @ J @ J,
            sym(V @ V @ (U * local)),
        ]
    )
    return np.stack(M)

