"""Per-run descriptors of the openEMS via results (sonuclar/fdtd/<key>/s.npz).

  il_53     |S21| (dB) at 53.125 GHz
  rl_53     |S11| (dB) at 53.125 GHz
  stub_db   stub loss = |S21|dB(reference) - |S21|dB(run) (reference: flush run of the same board/mesh)
  f_r       stub resonance: frequency of the maximum stub loss (host) or of the minimum of |S21| (ippich),
            reported only if it is an interior extremum of at least 3 dB
  z1, z2    mean port line impedance (openEMS Z_ref) over 5-50 GHz (host) / 2-40 GHz (ippich)
  c_ex      excess shunt capacitance vs the reference, from the pi-model shunt admittance
            Y11+Y12+Y21+Y22 averaged over 1-5 GHz (needs both excitations)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FD = HERE.parent / "sonuclar" / "fdtd"
C0 = 299792458.0


def load(key):
    d = FD / key
    z = np.load(d / "s.npz")
    meta = json.load(open(d / "meta.json"))
    return {k: z[k] for k in z.files}, meta


def db(x):
    return 20 * np.log10(np.abs(x) + 1e-300)


def at(f, y, f0):
    return float(np.interp(f0, f, y))


def s2y(S, z0):
    I = np.eye(2)
    return np.linalg.solve(z0 * (I + S), (I - S))


def shunt_c(z, zref, f1=1e9, f2=5e9):
    f = z["f"]
    S = np.empty((len(f), 2, 2), complex)
    S[:, 0, 0], S[:, 1, 0], S[:, 0, 1], S[:, 1, 1] = z["S11"], z["S21"], z["S12"], z["S22"]
    Y = np.array([s2y(s, zref) for s in S])
    ysh = Y.sum(axis=(1, 2))
    m = (f >= f1) & (f <= f2)
    return float(np.mean(ysh[m].imag / (2 * np.pi * f[m])))


def describe(key, ref=None):
    z, meta = load(key)
    f = z["f"]
    board = meta["case"].get("board", "host30")
    zref = meta.get("zref", 50.0)
    out = dict(key=key, board=board, stub=meta["case"].get("stub"), ncell=meta.get("ncell"),
               t_run={k: v for k, v in meta.items() if k.startswith("t_run")})
    s21 = db(z["S21"])
    out["il_53"] = at(f, s21, 53.125e9)
    out["il_26"] = at(f, s21, 26.5625e9)
    out["rl_53"] = at(f, db(z["S11"]), 53.125e9)
    if "S22" in z:
        out["rl2_53"] = at(f, db(z["S22"]), 53.125e9)
    band = (2e9, 40e9) if board == "ippich" else (5e9, 50e9)
    m = (f >= band[0]) & (f <= band[1])
    out["z1"] = float(np.mean(np.real(z["Z1_e1"][m])))
    out["z2"] = float(np.mean(np.real(z["Z2_e1"][m])))
    if board == "ippich":
        k = (f > 3e9) & (f < f[-1] * 0.98)
        i = np.argmin(np.where(k, s21, np.inf))
        depth = np.max(s21[k][: max(1, np.searchsorted(f[k], f[i]))]) - s21[i] if i > 0 else 0
        out["f_r"] = float(f[i]) if (k[i] and f[i] < f[k][-1] * 0.99 and depth > 3) else None
        out["s21_min"] = float(s21[i])
    if ref is not None:
        zr, mr = load(ref)
        assert np.allclose(zr["f"], f)
        loss = db(zr["S21"]) - s21
        out["stub_53"] = at(f, loss, 53.125e9)
        out["stub_26"] = at(f, loss, 26.5625e9)
        # resonance search band 3-90 GHz: above ~90 GHz the flush via itself is near cutoff
        # (|S21| < -10 dB), so a stub-loss maximum there is not a clean stub resonance
        kk = (f > 3e9) & (f < 90e9)
        i = int(np.argmax(np.where(kk, loss, -np.inf)))
        out["stub_max"] = float(loss[i])
        # first resonance = maximum of the first band in which the stub loss exceeds 3 dB
        above = kk & (loss > 3.0)
        if above.any():
            j0 = int(np.argmax(above))
            j1 = j0
            while j1 + 1 < len(f) and above[j1 + 1]:
                j1 += 1
            ii = j0 + int(np.argmax(loss[j0:j1 + 1]))
            out["f_r"] = float(f[ii]) if f[ii] < 89e9 else None
        else:
            out["f_r"] = None
        if "S22" in z and "S22" in zr:
            out["c_ex_fF"] = (shunt_c(z, zref) - shunt_c(zr, zref)) * 1e15
    return out


if __name__ == "__main__":
    keys = sys.argv[1:]
    ref = None
    for k in keys:
        if k.startswith("ref="):
            ref = k[4:]
    for k in keys:
        if not k.startswith("ref="):
            print(json.dumps(describe(k, ref), default=str))
