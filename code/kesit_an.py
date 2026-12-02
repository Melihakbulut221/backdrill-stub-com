"""Quasi-static 2-D cross-section solver for multi-conductor striplines in a layered, uniaxially
anisotropic dielectric.

div(eps grad phi) = 0 on a uniform square grid with cell-centred permittivity. Uniaxial medium:
eps_x (in-plane, x-flux) and eps_y (through-thickness, y-flux) per cell. An x-directed edge between
two nodes carries flux eps_x averaged over the two cells sharing that edge; a y-directed edge uses
eps_y. With eps_x == eps_y this is exactly the isotropic solver of the fiber-weave study
(scholar_makale/deneyler/kesit.py, validated against Cohn to <0.1 %).

Outputs per unit length (N conductors):
  C   Maxwell capacitance matrix, real permittivity               [F/m]
  C0  vacuum capacitance (same geometry)                          [F/m]
  L   = mu0 eps0 C0^-1                                             [H/m]
Dielectric loss and dispersion are handled outside (sensitivities, see `sens`).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

E0 = 8.8541878128e-12
MU0 = 4e-7 * np.pi
C_LIGHT = 299792458.0


def _pad(e):
    ny, nx = e.shape[0] + 1, e.shape[1] + 1
    p = np.zeros((ny + 1, nx + 1))
    p[1:-1, 1:-1] = e
    return p


def edge_eps(epsx, epsy):
    px, py = _pad(epsx), _pad(epsy)
    ex = 0.5 * (px[:-1, 1:-1] + px[1:, 1:-1])   # x-directed edges (ny, nx-1)
    ey = 0.5 * (py[1:-1, :-1] + py[1:-1, 1:])   # y-directed edges (ny-1, nx)
    return ex, ey


def laplacian(ex, ey):
    ny, nx = ey.shape[0] + 1, ex.shape[1] + 1
    idx = np.arange(ny * nx).reshape(ny, nx)
    rows, cols, vals = [], [], []
    for a, b, w in ((idx[:, :-1].ravel(), idx[:, 1:].ravel(), ex.ravel()),
                    (idx[:-1, :].ravel(), idx[1:, :].ravel(), ey.ravel())):
        rows += [a, b, a, b]; cols += [a, b, b, a]; vals += [w, w, -w, -w]
    return sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(ny * nx, ny * nx))


def capacitance(epsx, epsy, fixed, conductors, return_phi=False):
    ny, nx = fixed.shape
    fi = np.flatnonzero(~fixed.ravel())
    ex, ey = edge_eps(epsx, epsy)
    A = laplacian(ex, ey).tocsr()
    lu = spl.splu(A[fi][:, fi].tocsc())
    N = len(conductors)
    C = np.zeros((N, N))
    phis = []
    for j in range(N):
        phi = np.zeros(ny * nx)
        phi[conductors[j].ravel()] = 1.0
        phi[fi] = lu.solve(-(A[fi] @ phi))
        q = A @ phi
        for i in range(N):
            C[i, j] = E0 * q[conductors[i].ravel()].sum()
        phis.append(phi.reshape(ny, nx))
    C = 0.5 * (C + C.T)
    return (C, phis, ex, ey) if return_phi else C


def solve(epsx, epsy, fixed, conductors, C0=None):
    C = capacitance(epsx, epsy, fixed, conductors)
    if C0 is None:
        one = np.ones_like(epsx)
        C0 = capacitance(one, one, fixed, conductors)
    L = MU0 * E0 * np.linalg.inv(C0)
    return C, C0, L


def sens(epsx, epsy, fixed, conductors, labels):
    """Energy sensitivities dC/d(eps) per (material label, axis).

    labels: (ny-1, nx-1) int array of material ids. Returns dict {(id, 'x'|'y'): (N, N) matrix} with
    C = sum_k eps_k * dC/deps_k exactly (C is linear in the edge permittivities, and each edge
    permittivity is linear in the cell values). Computed from the solved potentials:
    dC_ij/d eps_cell = E0 * sum over the cell's edges of (1/2 weight) * dphi_i * dphi_j."""
    C, phis, ex, ey = capacitance(epsx, epsy, fixed, conductors, return_phi=True)
    N = len(conductors)
    out = {}
    ids = np.unique(labels)
    # an x-edge (j, i)-(j, i+1) at row j touches cells (j-1, i) and (j, i): weight 1/2 each
    for m in ids:
        mask = (labels == m).astype(float)
        pm = _pad(mask)
        wx = 0.5 * (pm[:-1, 1:-1] + pm[1:, 1:-1])     # share of each x-edge owned by material m
        wy = 0.5 * (pm[1:-1, :-1] + pm[1:-1, 1:])
        # dC_ij/d eps_m^x = E0 * sum over x-edges of (share of m) * dphi_i * dphi_j (stationarity)
        Dx = np.zeros((N, N)); Dy = np.zeros((N, N))
        for i in range(N):
            gxi = phis[i][:, 1:] - phis[i][:, :-1]; gyi = phis[i][1:, :] - phis[i][:-1, :]
            for j in range(i, N):
                gxj = phis[j][:, 1:] - phis[j][:, :-1]; gyj = phis[j][1:, :] - phis[j][:-1, :]
                Dx[i, j] = Dx[j, i] = E0 * (wx * gxi * gxj).sum()
                Dy[i, j] = Dy[j, i] = E0 * (wy * gyi * gyj).sum()
        out[(int(m), "x")] = Dx
        out[(int(m), "y")] = Dy
    return C, out


def grid(dx, b, traces, t, y_trace, x_extent):
    """Uniform grid for N traces between planes y=0 and y=b (grounded side walls far away).
    traces: list of (x_left, width) [m]; t: copper thickness; y_trace: bottom of the traces."""
    nx = int(round(x_extent / dx)) + 1
    ny = int(round(b / dx)) + 1
    fixed = np.zeros((ny, nx), bool)
    fixed[0, :] = fixed[-1, :] = True
    fixed[:, 0] = fixed[:, -1] = True
    conds = []
    j0 = int(round(y_trace / dx)); j1 = j0 + max(int(round(t / dx)), 0)
    for (xl, w) in traces:
        i0 = int(round(xl / dx)); i1 = int(round((xl + w) / dx))
        m = np.zeros((ny, nx), bool)
        m[j0:j1 + 1, i0:i1 + 1] = True
        conds.append(m)
        fixed |= m
    xc = (np.arange(nx - 1) + 0.5) * dx
    yc = (np.arange(ny - 1) + 0.5) * dx
    X, Y = np.meshgrid(xc, yc)
    return fixed, conds, X, Y
