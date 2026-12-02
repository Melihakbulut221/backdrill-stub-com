"""Independent quasi-static check of the stub's excess capacitance: axisymmetric (r, z) Laplace solver.

The via barrel (radius rv) at 1 V from the routing layer down to the stub end; ground planes at the
host30 plane levels with circular antipads (radius ra); a grounded cylinder at r = R_OUT stands for
the return-via ring; dielectric er = 3.4, air in the back-drill hole (radius rb) below the stub end.
The barrel above the routing layer is truncated at Z_TOP (same for every stub), so C(s) - C(0) is
the excess capacitance of the stub. Energy method: C = 2W/V^2, W = 1/2 sum eps |grad phi|^2 2 pi r dr dz.
Writes ../sonuclar/eksenel_c.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

E0 = 8.8541878128e-12
H = 100.0
Z_SIG = -1600.0
Z_BOT = -2900.0
PLANES = [-(k * H) for k in range(1, 29, 2)] + [Z_BOT]       # L2, L4, ..., L28 (even layers) and bottom pour
RV, RA, RB = 125.0, 375.0, 225.0
R_OUT = 600.0 - 125.0      # inner edge of the return-via ring
Z_TOP = -1100.0            # truncation of the barrel above the routing layer (5 layers up)


def solve(stub, d=2.5, z_top=Z_TOP):
    z_end = Z_SIG - stub
    nr = int(round(R_OUT / d)) + 1
    z0, z1 = Z_BOT - 200.0, z_top + 300.0
    nz = int(round((z1 - z0) / d)) + 1
    r = np.arange(nr) * d
    z = z0 + np.arange(nz) * d
    R, Z = np.meshgrid(r, z, indexing="ij")           # (nr, nz)
    # cell permittivity at cell centres
    rc = (r[:-1] + r[1:]) / 2
    zc = (z[:-1] + z[1:]) / 2
    RC, ZC = np.meshgrid(rc, zc, indexing="ij")
    eps = np.full(RC.shape, 3.4)
    eps[(RC < RB) & (ZC < z_end)] = 1.0               # back-drill hole (air)
    eps[ZC < Z_BOT] = 1.0                              # air below the board
    # Dirichlet nodes
    fixed = np.zeros(R.shape, bool)
    val = np.zeros(R.shape)
    via = (R <= RV + 1e-9) & (Z >= z_end - 1e-9) & (Z <= z_top + 1e-9)
    fixed |= via
    val[via] = 1.0
    for zp in [p for p in PLANES if z0 <= p <= z1]:
        if abs(zp - z[np.argmin(abs(z - zp))]) > 1e-6:
            raise ValueError("plane off grid")
        j = int(np.argmin(abs(z - zp)))
        m = r >= RA - 1e-9
        fixed[m, j] = True
    fixed[-1, :] = True                                # return-via ring (grounded cylinder)
    # finite-volume axisymmetric Laplacian: node (i,j) control volume; edge conductances
    N = nr * nz
    idx = np.arange(N).reshape(nr, nz)
    rows, cols, vals = [], [], []

    def add(a, b, g):
        rows.extend([a, b, a, b]); cols.extend([a, b, b, a]); vals.extend([g, g, -g, -g])

    # radial edges between (i,j)-(i+1,j): area = 2 pi r_{i+1/2} * dz_eff, eps avg of the two cells
    for i in range(nr - 1):
        rm = rc[i]
        e_lo = np.concatenate([[eps[i, 0]], eps[i, :]])   # cell below/above this node row (j-1/2, j+1/2)
        e_up = np.concatenate([eps[i, :], [eps[i, -1]]])
        ee = 0.5 * (e_lo + e_up)
        g = E0 * ee * 2 * np.pi * rm * d / d               # (area per unit) / length
        a = idx[i, :]; b = idx[i + 1, :]
        rows.extend(np.concatenate([a, b, a, b])); cols.extend(np.concatenate([a, b, b, a]))
        vals.extend(np.concatenate([g, g, -g, -g]))
    # axial edges between (i,j)-(i,j+1): area = pi (r_{i+1/2}^2 - r_{i-1/2}^2)
    rr_hi = np.concatenate([rc, [r[-1]]])
    rr_lo = np.concatenate([[0.0], rc])
    area = np.pi * (rr_hi ** 2 - rr_lo ** 2)
    for j in range(nz - 1):
        e_in = np.concatenate([[eps[0, j]], eps[:, j]])
        e_out = np.concatenate([eps[:, j], [eps[-1, j]]])
        ee = 0.5 * (e_in + e_out)
        g = E0 * ee * area / d
        a = idx[:, j]; b = idx[:, j + 1]
        rows.extend(np.concatenate([a, b, a, b])); cols.extend(np.concatenate([a, b, b, a]))
        vals.extend(np.concatenate([g, g, -g, -g]))
    A = sp.csr_matrix((np.array(vals, float), (np.array(rows), np.array(cols))), shape=(N, N))
    fx = fixed.ravel()
    free = ~fx
    phi = val.ravel().copy()
    rhs = -A[free][:, fx] @ phi[fx]
    phi[free] = spl.spsolve(A[free][:, free].tocsc(), rhs)
    W2 = phi @ (A @ phi)                                # = 2W (units: E0 * um) -> F after * 1e-6
    return W2 * 1e-6


if __name__ == "__main__":
    out = {}
    base = None
    for d in (5.0, 2.5):
        res = {}
        for s in (0, 50, 100, 150, 200, 300, 400):
            res[s] = solve(float(s), d=d)
        c0 = res[0]
        out[f"d{d}"] = {str(s): dict(C_fF=v * 1e15, C_ex_fF=(v - c0) * 1e15) for s, v in res.items()}
        print(d, {s: round((v - c0) * 1e15, 2) for s, v in res.items()})
    json.dump(out, open(Path(__file__).resolve().parent.parent / "sonuclar" / "eksenel_c.json", "w"), indent=1)
