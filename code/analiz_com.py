"""COM-side analysis: COM/ERL vs residual stub per context, additivity test (5x5 grid), back-drill
depth-tolerance Monte Carlo. Writes ../sonuclar/analiz_com.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "sonuclar"
COM = RES / "com"
STUBS = [0, 50, 100, 150, 200, 300, 400, 600, 800]
GRID = [0, 100, 200, 300, 400]
MIL = 25.4
FULL_UM = 1300.0


FD = RES / "fdtd"


def s_eff(s):
    """stub actually simulated (the stub end snaps to the production grid: 50 -> 66.7, 150 -> 166.7 um)"""
    if s == "tam":
        return FULL_UM
    m = json.load(open(FD / f"h_s{s}" / "meta.json"))
    v = m.get("info", {}).get("stub_eff")
    return float(v) if v is not None else float(s)


def load(key):
    p = COM / f"{key}.json"
    return json.load(open(p))["com"] if p.exists() else None


def curve(prefix):
    """COM, ERL vs stub for keys f'{prefix}{s}' (symmetric: both vias the same stub)."""
    rows = []
    for s in STUBS + ["tam"]:
        c = load(f"{prefix}{s}")
        if c is None:
            continue
        rows.append(dict(s=s_eff(s), s_nom=s, full=s == "tam", com=c["COM_dB"],
                         erl=c.get("ERL_dB"), erl11=c.get("ERL11"), erl22=c.get("ERL22"),
                         veo=c.get("VEO_mV"), fom_ild=c.get("FOM_ILD")))
    if rows and rows[0]["s"] == 0.0:
        for r in rows:
            r["dcom"] = r["com"] - rows[0]["com"]
            r["derl"] = None if r["erl"] is None or rows[0]["erl"] is None else r["erl"] - rows[0]["erl"]
    return rows


def grid8():
    G = np.full((len(GRID), len(GRID)), np.nan)
    for i, a in enumerate(GRID):
        for j, b in enumerate(GRID):
            c = load(f"bare_L8_s{a}") if a == b else load(f"bare_L8_t{a}_r{b}")
            if c is not None:
                G[i, j] = c["COM_dB"]
    if np.isnan(G).any():
        return None
    D = G - G[0, 0]
    add = D[:, [0]] + D[[0], :]          # g_tx(a) + g_rx(b)
    resid = D - add
    return dict(stubs=[s_eff(g) for g in GRID], com=G.tolist(), dcom=D.tolist(), resid=resid.tolist(),
                max_abs_resid=float(np.nanmax(np.abs(resid))), g_tx=D[:, 0].tolist(), g_rx=D[0, :].tolist())


def mc(g_tx, g_rx, s_max, dist, n=200000, seed=1):
    """ΔCOM samples for independent stubs on the tx and rx via. dist(rng, n) -> stub samples [um]."""
    rng = np.random.default_rng(seed)
    a, b = dist(rng, n), dist(rng, n)
    cut = (a < 0) | (b < 0)
    a, b = np.clip(a, 0, s_max), np.clip(b, 0, s_max)
    d = g_tx(a) + g_rx(b)
    d = d[~cut]
    q = np.percentile(d, [5, 50, 95])
    return dict(p_cut=float(cut.mean()), mean=float(d.mean()), p5=float(q[0]), p50=float(q[1]), p95=float(q[2]),
                spread_90=float(q[2] - q[0]), worst=float(d.min()))


def tolerance2d(sym_rows, grid, n=200000, seed=1):
    """Depth-tolerance MC on the 2-D (s_tx, s_rx) COM surface of the 8-in channel: bicubic spline
    through the 5x5 grid (0-400 um). Checked against the symmetric runs at 66.7 and 166.7 um."""
    from scipy.interpolate import RectBivariateSpline
    gs = np.array(grid["stubs"], float)
    D = np.array(grid["dcom"])
    sp = RectBivariateSpline(gs, gs, D, kx=3, ky=3, s=0)
    chk = {f"{r['s']:.1f}": dict(direct=r["dcom"], spline=float(sp(r["s"], r["s"])[0, 0]))
           for r in sym_rows if not r["full"] and r["s"] <= 400}

    def run(dist):
        rng = np.random.default_rng(seed)
        a, b = dist(rng, n), dist(rng, n)
        cut = (a < 0) | (b < 0)
        a, b = np.clip(a, 0, 400), np.clip(b, 0, 400)
        d = sp.ev(a, b)[~cut]
        q = np.percentile(d, [5, 50, 95])
        return dict(p_cut=float(cut.mean()), mean=float(d.mean()), p5=float(q[0]), p50=float(q[1]), p95=float(q[2]),
                    spread_90=float(q[2] - q[0]), worst=float(d.min()))

    out = dict(check=chk)
    out["mellitz_U50_150"] = run(lambda r, m: r.uniform(50, 150, m))
    for T in (25.4, 50.8, 76.2, 101.6):          # +-1, 2, 3, 4 mil
        out[f"normal_T{T:.0f}"] = run(lambda r, m, T=T: r.normal(T, T / 3, m))      # target = T (3 sigma), P(cut) ~ 0.13 %
        out[f"uniform_T{T:.0f}"] = run(lambda r, m, T=T: r.uniform(0, 2 * T, m))    # target = T, never cuts
    return out


def tolerance(sym_rows, grid):
    """Build g_tx, g_rx on 0..400 um. With the grid: edge values of the 5x5 grid; between grid points
    and at 50/150/250 um: the symmetric curve split in the tx/rx ratio of the nearest grid points."""
    s_sym = np.array([r["s"] for r in sym_rows if not r["full"] and r["s"] <= 400])
    d_sym = np.array([r["dcom"] for r in sym_rows if not r["full"] and r["s"] <= 400])
    if grid is not None:
        gs = np.array(grid["stubs"], float)
        gt, gr = np.array(grid["g_tx"]), np.array(grid["g_rx"])
        share = np.where(np.abs(gt + gr) > 1e-9, gt / np.where(np.abs(gt + gr) > 1e-9, gt + gr, 1), 0.5)
        sh = np.interp(s_sym, gs, share)
    else:
        sh = np.full_like(s_sym, 0.5)
    tx = PchipInterpolator(s_sym, d_sym * sh)
    rx = PchipInterpolator(s_sym, d_sym * (1 - sh))
    out = {}
    out["mellitz_U50_150"] = mc(tx, rx, 400, lambda r, n: r.uniform(50, 150, n))
    for T in (25.4, 50.8, 76.2, 101.6):
        out[f"normal_T{T:.0f}_target{T:.0f}"] = mc(tx, rx, 400, lambda r, n, T=T: r.normal(T, T / 3, n))
        out[f"uniform_T{T:.0f}_target{T:.0f}"] = mc(tx, rx, 400, lambda r, n, T=T: r.uniform(0, 2 * T, n))
    return out


if __name__ == "__main__":
    res = {}
    for L in (3, 8, 13):
        res[f"bare_L{L}"] = curve(f"bare_L{L}_s")
    res["tf"] = curve("tf_s")
    res["grid8"] = grid8()
    if res["bare_L8"]:
        res["tol_bare_L8"] = tolerance(res["bare_L8"], res["grid8"])
        if res["grid8"]:
            res["tol2d_bare_L8"] = tolerance2d(res["bare_L8"], res["grid8"])
    for k in ("bare_L3", "bare_L13", "tf"):
        if res[k] and len(res[k]) >= 8:
            res[f"tol_{k}"] = tolerance(res[k], None)
    json.dump(res, open(RES / "analiz_com.json", "w"), indent=1)
    for k in ("bare_L3", "bare_L8", "bare_L13", "tf"):
        print(k)
        for r in res[k]:
            print(f"   s={r['s']:6.0f} COM={r['com']:.3f} dCOM={r.get('dcom', float('nan')):+.3f} ERL={r['erl']} dERL={r.get('derl')}")
    if res["grid8"]:
        print("grid max |resid|", res["grid8"]["max_abs_resid"])
    for k in [k for k in res if k.startswith("tol_")]:
        print(k, json.dumps(res[k], indent=0)[:1500])
