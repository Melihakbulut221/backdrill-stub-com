"""Channel assembly for COM: via (openEMS, odd mode) + causal stripline model + via.

Conventions
- Via 2-port (odd mode, 50 ohm per line = 100 ohm differential): port 1 = top coax (BGA ball /
  connector pin side, reference plane 0.25 mm above the pad), port 2 = stripline on L17, reference
  plane `MEAS_X` um from the via axis (that stripline length is part of the via file and is subtracted
  from the trace length).
- Trace: TEM line, Z0 = 50 ohm (odd), Djordjevic-Sarkar dielectric (Dk 3.4, Df 0.002 at 53.125 GHz,
  same as the FDTD model) + causal skin-effect conductor term scaled so that the total loss is
  1.5 dB/in at 53.125 GHz (host PCB loss of Gore & Mellitz, IEEE P802.3dj 2023).
- COM four-port order [P_in, P_out, N_in, N_out]; the differential pair is built from the odd-mode
  two-port with no P/N coupling and Scc = Sdd (symmetric structure: no mode conversion), so the COM
  Sdd equals the simulated odd-mode response exactly.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import skrf as rf

ROOT = Path(__file__).resolve().parents[2]
C0 = 299792458.0
E0 = 8.8541878128e-12
IN = 0.0254
F = np.arange(1, 10001) * 10e6          # 10 MHz .. 100 GHz (COM / Task Force grid)
F_NYQ = 53.125e9
DK, DF = 3.4, 0.002
LOSS_DB_IN = 1.5
MEAS_X = 1300e-6                          # host30: stripline port reference plane from the via axis
Z0 = 50.0


def ds_eps(f, dk=DK, df=DF, fref=F_NYQ, m1=3.0, m2=12.0):
    """Djordjevic-Sarkar complex permittivity with eps' = dk and tan d = df at fref (exact)."""
    w = 2 * np.pi * np.asarray(f, float)
    w1, w2 = 2 * np.pi * 10 ** m1, 2 * np.pi * 10 ** m2

    def shape(wx):
        return np.log10((w2 + 1j * wx) / (w1 + 1j * wx)) / (m2 - m1)

    sr = shape(2 * np.pi * fref)
    d_eps = -df * dk / sr.imag            # imag part of eps = -df*dk at fref  (eps = e' - j e'')
    e_inf = dk - d_eps * sr.real
    return e_inf + d_eps * shape(w)


def _rlgc(f, k_skin):
    eps = ds_eps(f)
    vref = C0 / np.sqrt(DK)
    Lp = Z0 / vref
    Cref = 1 / (Z0 * vref)
    w = 2 * np.pi * f
    Zs = 1j * w * Lp + (1 + 1j) * k_skin * np.sqrt(f)
    Ys = 1j * w * Cref * eps / DK
    return Zs, Ys


def _gamma(f, k_skin):
    Zs, Ys = _rlgc(f, k_skin)
    return np.sqrt(Zs * Ys), np.sqrt(Zs / Ys)


def _k_skin():
    """Choose the skin coefficient so that |S21| of 1 in of matched line = -1.5 dB at Nyquist."""
    lo, hi = 0.0, 1e-2
    for _ in range(80):
        k = 0.5 * (lo + hi)
        g, _ = _gamma(np.array([F_NYQ]), k)
        db = 8.685889638 * g.real[0] * IN
        lo, hi = (k, hi) if db < LOSS_DB_IN else (lo, k)
    return 0.5 * (lo + hi)


K_SKIN = _k_skin()


def line_s(f, length):
    """2-port S (50 ohm reference) of the trace model."""
    g, zc = _gamma(f, K_SKIN)
    gl = g * length
    A = np.cosh(gl); B = zc * np.sinh(gl); C = np.sinh(gl) / zc; D = A
    den = A + B / Z0 + C * Z0 + D
    S = np.empty((len(f), 2, 2), complex)
    S[:, 0, 0] = (A + B / Z0 - C * Z0 - D) / den
    S[:, 1, 1] = (-A + B / Z0 - C * Z0 + D) / den
    S[:, 0, 1] = S[:, 1, 0] = 2 / den
    return S


def load_via(d, f=F):
    """Odd-mode 2-port of an openEMS run (s.npz), interpolated onto f (real/imag after removing
    the bulk delay, so the interpolation is smooth)."""
    z = np.load(Path(d) / "s.npz")
    fs = z["f"]
    S = np.empty((len(fs), 2, 2), complex)
    S[:, 0, 0], S[:, 1, 0] = z["S11"], z["S21"]
    S[:, 0, 1], S[:, 1, 1] = z["S12"], z["S22"]
    out = np.empty((len(f), 2, 2), complex)
    for i in range(2):
        for j in range(2):
            s = S[:, i, j]
            ph = np.unwrap(np.angle(s))
            out[:, i, j] = np.interp(f, fs, np.abs(s)) * np.exp(1j * np.interp(f, fs, ph))
    return out


def flip(S):
    return S[:, ::-1, ::-1]


def cascade2(*nets, f=F):
    out = None
    for S in nets:
        n = rf.Network(frequency=rf.Frequency.from_f(f, unit="hz"), s=S, z0=Z0)
        out = n if out is None else out ** n
    return out.s


def se4(Sdd):
    """Odd-mode 2-port -> COM four-port [P_in, P_out, N_in, N_out] with Scc = Sdd, no coupling."""
    S = np.zeros((Sdd.shape[0], 4, 4), complex)
    S[:, 0, 0], S[:, 0, 1], S[:, 1, 0], S[:, 1, 1] = Sdd[:, 0, 0], Sdd[:, 0, 1], Sdd[:, 1, 0], Sdd[:, 1, 1]
    S[:, 2:, 2:] = S[:, :2, :2]
    return S


def host_channel(via_tx, via_rx, length, f=F):
    """via_tx (coax->strip) + trace + via_rx reversed (strip->coax); `length` = total trace length
    between via axes [m]."""
    lt = length - 2 * MEAS_X
    assert lt > 0
    return cascade2(via_tx, line_s(f, lt), flip(via_rx), f=f)


def write_s4p(fn, S4, f=F):
    nw = rf.Network(frequency=rf.Frequency.from_f(f, unit="hz"), s=S4, z0=Z0)
    nw.write_touchstone(str(Path(fn).with_suffix("")), form="ri")
    return Path(fn).with_suffix(".s4p")


if __name__ == "__main__":
    g, zc = _gamma(np.array([1e9, 26.5625e9, F_NYQ]), K_SKIN)
    print("K_SKIN", K_SKIN, "dB/in", 8.6859 * g.real * IN, "Zc", zc)
    S = line_s(F, 0.1)
    print("|S21| 10 cm @53G", 20 * np.log10(abs(S[5311, 1, 0])), "S11", 20 * np.log10(abs(S[5311, 0, 0]) + 1e-30))
