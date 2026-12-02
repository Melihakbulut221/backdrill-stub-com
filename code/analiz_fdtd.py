"""FDTD-side analysis: Ippich validation, host stub sweep descriptors, convergence (GCI), port lines.
Writes ../sonuclar/analiz_fdtd.json."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import analiz_via as AV

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "sonuclar"
FD = RES / "fdtd"
C0 = 299792458.0
MIL = 25.4
HOST_STUBS = [0, 50, 100, 150, 200, 300, 400, 600, 800, "tam"]
HOST_FULL_UM = 1300.0          # L17 (z = -1600) to the bottom surface (z = -2900)
IPPICH_FULL_UM = 2460.5        # L3 (z = -500.5) to the bottom surface (z = -2961)


def have(k):
    return (FD / k / "s.npz").exists()


def ippich(prefix="j_"):
    """prefix j_ = validation set (50 um grid, SE06-SE10); i_ = earlier 40 um grid (SE04-SE06)."""
    meas = json.load(open(RES / "ippich_olcum.json"))
    rows = []
    for se in ["SE04", "SE05", "SE06", "SE07", "SE08", "SE09", "SE10"]:
        k = f"{prefix}{se}"
        nopad = None
        if se == "SE10" and have(f"{prefix}SE10b"):      # corrected model: bottom pad of the through via
            nopad = AV.describe(k)["f_r"] / 1e9 if have(k) else None
            k = f"{prefix}SE10b"
        if not have(k):
            continue
        d = AV.describe(k)
        m = json.load(open(FD / k / "meta.json"))
        s_eff = m.get("info", {}).get("stub_eff") or IPPICH_FULL_UM
        fm = meas[se]["f_r_GHz"]
        fs = d["f_r"] / 1e9 if d["f_r"] else None
        band = []
        for tag in ["rv125", "rv175", "ra50", "ra90", "g1300", "g2000"]:
            kk = f"{prefix}{se}_{tag}"
            if have(kk):
                dd = AV.describe(kk)
                if dd["f_r"]:
                    band.append((tag, dd["f_r"] / 1e9))
        variants = {}
        for kk, lab in [(f"{prefix}{se}", "no bottom pad"), (f"{prefix}{se}c", "outer prepreg 240 um"),
                        (f"{prefix}{se}d", "core Dk 4.4"), (f"{prefix}{se}e", "outer prepreg + L6 NFP")]:
            if kk != k and have(kk):
                dd = AV.describe(kk)
                if dd["f_r"]:
                    variants[lab] = dd["f_r"] / 1e9
        s_ref = meas[se]["stub_um"] or s_eff
        f_tem = C0 / (4 * s_ref * 1e-6 * np.sqrt(3.75)) / 1e9
        rows.append(dict(se=se, stub_meas=meas[se]["stub_um"], stub_eff=s_eff, f_meas=fm, f_sim=fs,
                         err_pct=None if fs is None else 100 * (fs - fm) / fm, f_tem=f_tem,
                         band=band, band_lo=min([b[1] for b in band] + ([fs] if fs else [])) if band else None,
                         band_hi=max([b[1] for b in band] + ([fs] if fs else [])) if band else None,
                         z1=d["z1"], z2=d["z2"], used=se not in ("SE04", "SE05"), f_sim_nopad=nopad, key=k, variants=variants))
    # the simulated stub end snaps to a grid plane (stub_eff); compare at the measured stub length by
    # log-log interpolation of the simulated f_r(s) curve over the backdrilled cases
    sim = sorted((r["stub_eff"], r["f_sim"]) for r in rows if r["f_sim"] and r["stub_meas"])
    if len(sim) >= 2:
        ls, lf = np.log([a for a, _ in sim]), np.log([b for _, b in sim])
        for r in rows:
            if r["f_sim"] and r["stub_meas"]:
                f_i = float(np.exp(np.interp(np.log(r["stub_meas"]), ls, lf)))
                r["f_sim_at_meas"] = f_i
                r["err_pct_at_meas"] = 100 * (f_i - r["f_meas"]) / r["f_meas"]
            elif r["f_sim"]:
                r["f_sim_at_meas"] = r["f_sim"]
                r["err_pct_at_meas"] = r["err_pct"]
    return rows


def host(mesh_tag=""):
    ref = f"h_s0{mesh_tag}"
    rows = []
    for s in HOST_STUBS:
        k = f"h_s{s}{mesh_tag}"
        if not have(k):
            continue
        d = AV.describe(k, ref=ref if have(ref) and k != ref else None)
        m = json.load(open(FD / k / "meta.json"))
        s_eff = HOST_FULL_UM if s == "tam" else (m.get("info", {}).get("stub_eff") or float(s))
        d["stub_um"] = s_eff
        d["stub_mil"] = s_eff / MIL
        d["f_tem"] = C0 / (4 * s_eff * 1e-6 * np.sqrt(3.4)) / 1e9 if s_eff > 0 else None
        if d.get("f_r") and d["f_tem"]:
            d["ratio"] = d["f_r"] / 1e9 / d["f_tem"]
        rows.append(d)
    return rows


def gci(f1, f2, f3, r):
    """Roache GCI for fine f1, medium f2, coarse f3 with constant ratio r."""
    e21, e32 = f2 - f1, f3 - f2
    if e21 == 0 or e32 == 0 or np.sign(e21) != np.sign(e32):
        p = None
        ext = None
        g = 1.25 * abs(e21) / max(abs(f1), 1e-12) if False else None
        return dict(p=None, extrap=None, gci_fine=None, monotone=False, e21=e21, e32=e32)
    p = np.log(abs(e32 / e21)) / np.log(r)
    ext = f1 + (f1 - f2) / (r ** p - 1)
    g = 1.25 * abs(e21) / (r ** p - 1)
    return dict(p=float(p), extrap=float(ext), gci_fine=float(g), monotone=True, e21=e21, e32=e32)


def convergence():
    out = {}
    lv = [("m20", 20.0), ("", 30.0), ("m45", 45.0)]       # fine, production (medium), coarse
    keys = {tag: (f"h_s200_{tag}" if tag else "h_s200", f"h_s0_{tag}" if tag else "h_s0") for tag, _ in lv}
    if not all(have(a) and have(b) for a, b in keys.values()):
        return None
    vals = {}
    for tag, h in lv:
        k, r = keys[tag]
        d = AV.describe(k, ref=r)
        vals[tag] = dict(h=h, il_53=d["il_53"], rl_53=d["rl_53"], stub_53=d["stub_53"], f_r=(d["f_r"] or np.nan) / 1e9,
                         il_53_flush=AV.describe(r)["il_53"])
    out["levels"] = vals
    for q in ("il_53", "rl_53", "stub_53", "f_r", "il_53_flush"):
        out[q] = gci(vals["m20"][q], vals[""][q], vals["m45"][q], 1.5)
    return out


if __name__ == "__main__":
    res = dict(ippich=ippich("j_"), ippich40=ippich("i_"), host=host(), conv=convergence())
    json.dump(res, open(RES / "analiz_fdtd.json", "w"), indent=1, default=float)
    for r in res["ippich"]:
        print(r["se"], r["stub_eff"], "meas", r["f_meas"], "sim", r["f_sim"], "err%", r["err_pct"], "band", r["band_lo"], r["band_hi"])
    for r in res["host"]:
        print(r["key"], round(r["stub_mil"], 2), "IL53", round(r["il_53"], 3), "RL53", round(r["rl_53"], 2),
              "dIL53", r.get("stub_53"), "f_r", r.get("f_r"), "ratio", r.get("ratio"), "Cex", r.get("c_ex_fF"))
    print(json.dumps(res["conv"], indent=1, default=float)[:2000] if res["conv"] else "no convergence data yet")
