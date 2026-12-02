"""Closed-form / 2-D references for the port lines of the 3-D models (validation V1, V2).

- Centred zero-thickness stripline: Cohn's exact conformal-mapping result
    Z0 = 30*pi/sqrt(er) * K(k)/K(k'),  k = sech(pi*w/(2b)),  k' = tanh(pi*w/(2b))
- Air coax: Z0 = 60 ln(ro/ri)
- 2-D finite-difference cross-section solver of the earlier papers (fext_makale/deneyler/kesit_an.py)
  for the same strip, as an independent numerical check (and for layered dielectrics).
Writes ../sonuclar/analitik.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import ellipk

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import kesit_an as KA  # noqa: E402


def cohn(w, b, er):
    x = np.pi * w / (2 * b)
    k = 1 / np.cosh(x)
    kp = np.tanh(x)
    return 30 * np.pi / np.sqrt(er) * ellipk(k ** 2) / ellipk(kp ** 2)


def fd(w, b, er_top, er_bot, dx=2.5e-6):
    X = 8 * b + w
    f, c, _, _ = KA.grid(dx, b, [(X / 2 - w / 2, w)], 0, b / 2, X)
    e = np.empty((f.shape[0] - 1, f.shape[1] - 1))
    ny = e.shape[0]
    e[: ny // 2, :] = er_bot
    e[ny // 2:, :] = er_top
    C, C0, L = KA.solve(e, e, f, c)
    z = np.sqrt(L[0, 0] / C[0, 0])
    eeff = C[0, 0] / C0[0, 0]
    return float(z), float(eeff)


if __name__ == "__main__":
    out = {}
    w, b = 115e-6, 200e-6
    out["host30"] = dict(cohn=float(cohn(w, b, 3.4)), fd=fd(w, b, 3.4, 3.4), coax=60 * np.log(np.exp(50 / 60)))
    w, b = 280e-6, 481e-6
    out["ippich"] = dict(cohn_375=float(cohn(w, b, 3.75)), fd=fd(w, b, 3.8, 3.7))
    print(json.dumps(out, indent=1))
    (HERE.parent / "sonuclar").mkdir(exist_ok=True)
    json.dump(out, open(HERE.parent / "sonuclar" / "analitik.json", "w"), indent=1)
