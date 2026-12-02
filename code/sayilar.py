"""Numbers and tables for the paper -> ../makale/sayilar.tex, tablo_*.tex (run after analiz_fdtd.py and
analiz_com.py)."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "sonuclar"
MK = HERE.parent / "makale"
MIL = 25.4
FA = json.load(open(RES / "analiz_fdtd.json"))
FC = json.load(open(RES / "analiz_com.json")) if (RES / "analiz_com.json").exists() else {}
AN = json.load(open(RES / "analitik.json"))
EC = json.load(open(RES / "eksenel_c.json"))

macros = {}


def m(name, val, fmt="{:.2f}"):
    macros[name] = fmt.format(val) if isinstance(val, (int, float, np.floating)) else str(val)


def host_row(stub):
    for r in FA["host"]:
        if (stub == "tam" and r["key"] == "h_stam") or r["key"] == f"h_s{stub}":
            return r
    return None


# ---------------- verification: port lines ----------------
h0 = host_row(0)
m("ZCohn", AN["host30"]["cohn"])
m("ZFD", AN["host30"]["fd"][0])
if h0:
    m("ZstripO", h0["z2"])
    m("ZcoaxO", h0["z1"])
    m("ZstripErr", 100 * (h0["z2"] - AN["host30"]["cohn"]) / AN["host30"]["cohn"], "{:+.1f}")
    m("ZcoaxErr", 100 * (h0["z1"] - 50.0) / 50.0, "{:+.1f}")
    m("RLflush", h0["rl_53"], "{:.1f}")
    m("ILflush", h0["il_53"])

# ---------------- convergence ----------------
cv = FA.get("conv")
if cv:
    L = cv["levels"]
    for tag, nm in (("m45", "C"), ("", "M"), ("m20", "F")):
        m(f"ILfl{nm}", L[tag]["il_53_flush"])
        m(f"ILst{nm}", L[tag]["il_53"])
        m(f"dIL{nm}", L[tag]["stub_53"], "{:.3f}")
        m(f"RLst{nm}", L[tag]["rl_53"], "{:.1f}")

# ---------------- validation (Ippich) ----------------
rows = [r for r in FA["ippich"] if r["used"]]
if rows:
    errs = [r["err_pct_at_meas"] for r in rows if r.get("err_pct_at_meas") is not None and r["se"] != "SE10"]
    m("IpMaxErr", max(abs(e) for e in errs), "{:.1f}")
    m("IpMeanErr", float(np.mean(errs)), "{:+.1f}")
    m("IpN", len(errs), "{:d}")
    lines = []
    for r in rows:
        band = "--" if r["band_lo"] is None else f"{r['band_lo']:.1f}--{r['band_hi']:.1f}"
        lines.append(f"{r['se']} & {('%.0f' % r['stub_meas']) if r['stub_meas'] else 'full'} & "
                     f"{r['stub_eff']:.0f} & {r['f_meas']:.1f} & {r['f_sim']:.1f} & "
                     f"{r.get('f_sim_at_meas', r['f_sim']):.1f} & {r.get('err_pct_at_meas', r['err_pct']):+.1f} & {band} & {r['f_tem']:.1f} \\\\")
    (MK / "tablo_ippich.tex").write_text("\n".join(lines) + "\n")

# ---------------- host physics ----------------
lines = []


def fmt(v, f, none="--"):
    return none if v is None else f.format(v)


for r in FA["host"]:
    s = r["stub_um"]
    lab = "full" if r["key"] == "h_stam" else f"{s:.0f}"
    xs_ax = sorted(int(k) for k in EC["d2.5"])
    cax = (float(np.interp(s, xs_ax, [EC["d2.5"][str(k)]["C_ex_fF"] for k in xs_ax]))
           if r["key"] != "h_stam" else None)
    fr = r.get("f_r")
    cells = [lab, f"{s / MIL:.1f}", fmt(r.get("stub_26"), "{:.2f}"), fmt(r.get("stub_53"), "{:.2f}"),
             f"{r['rl_53']:.1f}", fmt(None if not fr else fr / 1e9, "{:.1f}"), fmt(r.get("f_tem"), "{:.0f}"),
             fmt(r.get("ratio"), "{:.2f}"), fmt(r.get("c_ex_fF"), "{:.1f}"), fmt(cax, "{:.1f}")]
    lines.append(" & ".join(cells) + " \\\\")
(MK / "tablo_host.tex").write_text("\n".join(lines) + "\n")
m("CaxPerUm", EC["d2.5"]["100"]["C_ex_fF"] / 100.0, "{:.3f}")
m("CaxSix", EC["d2.5"]["150"]["C_ex_fF"], "{:.1f}")

# ---------------- COM ----------------
if FC:
    lines = []
    ctxs = [("bare_L3", "3 in"), ("bare_L8", "8 in"), ("bare_L13", "13 in"), ("tf", "TF+seg")]
    stubs = sorted({r["s"] for k, _ in ctxs for r in FC.get(k, [])})
    for s in stubs:
        cells = []
        for k, _ in ctxs:
            rr = [r for r in FC.get(k, []) if r["s"] == s]
            cells.append("--" if not rr else f"{rr[0]['dcom']:+.2f}")
        rr8 = [r for r in FC.get("bare_L8", []) if r["s"] == s]
        erl = "--" if not rr8 or rr8[0]["erl"] is None else f"{rr8[0]['erl']:.1f}"
        lab = "full" if s >= 1299 else f"{s:.0f}"
        lines.append(f"{lab} & {s / MIL:.1f} & " + " & ".join(cells) + f" & {erl} \\\\")
    (MK / "tablo_com.tex").write_text("\n".join(lines) + "\n")
    for k, nm in (("bare_L3", "Three"), ("bare_L8", "Eight"), ("bare_L13", "Thirteen"), ("tf", "TF")):
        if FC.get(k):
            m(f"COMflush{nm}", FC[k][0]["com"])
    if FC.get("grid8"):
        m("GridResid", FC["grid8"]["max_abs_resid"], "{:.2f}")


# ---------------- tolerance and additivity tables (8-in channel) ----------------
if FC.get("tol2d_bare_L8"):
    T = FC["tol2d_bare_L8"]
    rows_t = [("uniform 2--6 mil (Task Force)", "mellitz_U50_150")]
    for t, n in ((25, 1), (51, 2), (76, 3), (102, 4)):
        rows_t.append((f"normal, target {n} mil, 3$\\sigma$ = {n} mil", f"normal_T{t}"))
        rows_t.append((f"uniform, {n} $\\pm$ {n} mil", f"uniform_T{t}"))
    lines = []
    for lab, k in rows_t:
        v = T[k]
        lines.append(f"{lab} & {v['p_cut'] * 100:.2f} & {v['p50']:+.2f} & {v['p5']:+.2f} & {v['worst']:+.2f} \\\\")
    (MK / "tablo_tol.tex").write_text("\n".join(lines) + "\n")
    chk = T["check"]
    m("SplineErr", max(abs(v["direct"] - v["spline"]) for v in chk.values()), "{:.2f}")
if FC.get("grid8"):
    G = FC["grid8"]
    lines = []
    for i, a in enumerate(G["stubs"]):
        lines.append(f"{a:.0f} & " + " & ".join(f"{x:+.2f}" for x in G["dcom"][i]) + " \\\\")
    (MK / "tablo_grid.tex").write_text("\n".join(lines) + "\n")
print("tables written")

(MK / "sayilar.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in sorted(macros.items())))
print(len(macros), "macros")

# typographic minus in generated tables and macros
import re as _re
for fn in list(MK.glob("tablo_*.tex")) + [MK / "sayilar.tex"]:
    t = fn.read_text()
    t2 = _re.sub(r"(?<![\w$\\-])-(?=\d)", r"\\ensuremath{-}", t)
    t2 = _re.sub(r"(?<![\w$\\])\+(?=\d)", r"\\ensuremath{+}", t2)
    fn.write_text(t2)
