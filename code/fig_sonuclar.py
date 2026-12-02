"""Result figures: Ippich validation, host S-parameters vs stub, resonance ratio + excess capacitance,
COM/ERL vs stub, tolerance distributions."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "sonuclar"
OUT = HERE.parent / "makale" / "sekiller"
C0 = 299792458.0
MIL = 25.4
plt.rcParams.update({"font.size": 7.5, "axes.grid": True, "grid.alpha": 0.3, "lines.linewidth": 1.1})
FA = json.load(open(RES / "analiz_fdtd.json"))


def db(x):
    return 20 * np.log10(np.abs(x) + 1e-300)


def fig_ippich():
    rows = FA["ippich"]
    fig, ax = plt.subplots(figsize=(3.45, 2.5))
    s = np.linspace(250, 2600, 200)
    ax.plot(s, C0 / (4 * s * 1e-6 * np.sqrt(3.75)) / 1e9, "k:", lw=0.9, label=r"$c/(4s\sqrt{\varepsilon_r})$")
    for r in rows:
        x = r["stub_meas"] or r["stub_eff"]
        mk = "o" if r["used"] else "o"
        ax.plot(x, r["f_meas"], mk, mfc="white" if not r["used"] else "C3", mec="C3", ms=4.5,
                label="measured [Ippich]" if r["se"] == "SE06" else None)
        if r["f_sim"]:
            ax.plot(r["stub_eff"], r["f_sim"], "s", color="C0", ms=3.5, label="openEMS" if r["se"] == "SE06" else None)
        if r["band_lo"] is not None:
            ax.plot([r["stub_eff"]] * 2, [r["band_lo"], r["band_hi"]], "-", color="C0", lw=2.5, alpha=0.35,
                    label="geometry band" if r["se"] == "SE07" else None)
    meas = json.load(open(RES / "ippich_olcum.json"))
    for r in FA.get("ippich40", []):
        if r["se"] in ("SE04", "SE05"):
            ax.plot(meas[r["se"]]["stub_um"], r["f_meas"], "o", mfc="white", mec="C3", ms=4.5,
                    label="measured, at 40 GHz limit" if r["se"] == "SE04" else None)
            ax.plot(r["stub_eff"], r["f_sim"], "s", mfc="white", mec="C0", ms=3.5,
                    label="openEMS (40 µm grid)" if r["se"] == "SE04" else None)
    for r in rows:
        if r.get("variants"):
            vv = list(r["variants"].values())
            ax.plot([r["stub_eff"] + 40] * len(vv), vv, "x", color="0.4", ms=3.5,
                    label="SE10/SE09 sensitivity runs" if r["se"] == "SE09" else None)
    ax.axhline(40, color="0.5", lw=0.7, ls="--")
    ax.text(1100, 40.7, "40 GHz VNA limit", fontsize=6.5, color="0.4")
    ax.set_xlabel("residual stub $s$ (µm)")
    ax.set_ylabel("stub resonance (GHz)")
    ax.set_ylim(5, 50)
    ax.legend(fontsize=5.8, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "ippich.pdf")
    fig.savefig(OUT / "ippich.png", dpi=200)


def fig_sparam():
    keys = [r["key"] for r in FA["host"]]
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5))
    cm = plt.get_cmap("viridis")
    for i, k in enumerate(keys):
        z = np.load(RES / "fdtd" / k / "s.npz")
        f = z["f"] / 1e9
        r = FA["host"][i]
        lab = "full" if k.endswith("tam") else f"{r['stub_um']:.0f} µm"
        c = cm(i / max(1, len(keys) - 1))
        axs[0].plot(f, db(z["S21"]), color=c, label=lab)
        axs[1].plot(f, db(z["S11"]), color=c)
    for a in axs:
        a.axvline(53.125, color="r", lw=0.7, ls="--")
        a.set_xlabel("frequency (GHz)")
        a.set_xlim(0, 120)
    axs[0].set_ylabel(r"$|S_{dd21}|$ (dB)")
    axs[0].set_ylim(-15, 0.5)
    axs[1].set_ylabel(r"$|S_{dd11}|$ (dB)")
    axs[1].set_ylim(-40, 0)
    axs[0].legend(fontsize=5.5, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "sparam.pdf")
    fig.savefig(OUT / "sparam.png", dpi=200)


def fig_fizik():
    h = [r for r in FA["host"] if r.get("stub_um", 0) > 0]
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.4))
    x = [r["stub_um"] for r in h if r.get("ratio")]
    y = [r["ratio"] for r in h if r.get("ratio")]
    axs[0].plot(x, y, "s-", color="C0", label="host via (openEMS)")
    ip = [r for r in FA["ippich"] if r["f_sim"]]
    axs[0].plot([r["stub_eff"] for r in ip], [r["f_meas"] / r["f_tem"] for r in ip], "o", mfc="white", mec="C3",
                label="Ippich, measured")
    axs[0].plot([r["stub_eff"] for r in ip], [r["f_sim"] / r["f_tem"] for r in ip], "^", color="C2", ms=3.5,
                label="Ippich, openEMS")
    s8 = 8 * MIL
    axs[0].plot([s8], [65.0 / (C0 / (4 * s8 * 1e-6 * np.sqrt(3.4)) / 1e9)], "D", color="0.3", ms=4,
                label="8 mil, 65 GHz [Li 2022] ($\\varepsilon_r$ 3.4 assumed)")
    axs[0].axhline(1, color="k", lw=0.7, ls=":")
    axs[0].set_xscale("log")
    axs[0].set_ylim(0.25, 1.05)
    axs[0].set_xticks([200, 400, 700, 1000, 2000])
    axs[0].set_xticklabels(["200", "400", "700", "1000", "2000"])
    axs[0].minorticks_off()
    axs[0].set_xlabel("residual stub $s$ (µm)")
    axs[0].set_ylabel(r"$f_r / f_{\rm TEM}$")
    axs[0].legend(fontsize=6)
    xc = [r["stub_um"] for r in h if r.get("c_ex_fF") is not None and r["stub_um"] <= 800]
    yc = [r["c_ex_fF"] for r in h if r.get("c_ex_fF") is not None and r["stub_um"] <= 800]
    axs[1].plot(xc, yc, "o-", color="C1", label="FDTD (1-5 GHz)")
    ec = json.load(open(RES / "eksenel_c.json"))["d2.5"]
    xe = sorted(int(k) for k in ec)
    axs[1].plot(xe, [ec[str(k)]["C_ex_fF"] for k in xe], "s--", color="C4", ms=3, label="axisymmetric electrostatic")
    axs[1].legend(fontsize=6, loc="upper left")
    axs[1].axhline(29, color="0.4", ls="--", lw=0.8)
    axs[1].text(215, 25.5, "COM host model $C_0$ = 29 fF", fontsize=6.5, color="0.3")
    axs[1].set_xlabel("residual stub $s$ (µm)")
    axs[1].set_ylabel("excess shunt capacitance (fF)")
    fig.tight_layout()
    fig.savefig(OUT / "fizik.pdf")
    fig.savefig(OUT / "fizik.png", dpi=200)


def fig_com():
    FC = json.load(open(RES / "analiz_com.json"))
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for k, lab, c in (("bare_L3", "host 3 in", "C0"), ("bare_L8", "host 8 in", "C1"), ("bare_L13", "host 13 in", "C2"),
                      ("tf", "Task Force CR + host seg.", "C3")):
        rows = [r for r in FC.get(k, []) if not r["full"]]
        ls = "--" if k == "bare_L3" else "-"
        if not rows:
            continue
        s = [r["s"] / MIL for r in rows]
        axs[0].plot(s, [r["dcom"] for r in rows], "o" + ls, color=c, ms=3, label=lab)
        if rows[0].get("erl") is not None:
            axs[1].plot(s, [r["erl"] for r in rows], "o" + ls, color=c, ms=3, label=lab)
    axs[0].set_xlabel("residual stub $s$ (mil)")
    axs[0].set_ylabel(r"$\Delta$COM vs flush (dB)")
    axs[1].set_xlabel("residual stub $s$ (mil)")
    axs[1].set_ylabel("ERL (dB)")
    axs[0].legend(fontsize=6)
    axs[0].set_title("(a)", fontsize=8)
    axs[1].set_title("(b)", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "com.pdf")
    fig.savefig(OUT / "com.png", dpi=200)


if __name__ == "__main__":
    import sys
    for name in sys.argv[1:] or ["ippich", "sparam", "fizik", "com"]:
        try:
            globals()[f"fig_{name}"]()
            print("ok", name)
        except Exception as e:  # noqa: BLE001
            print("skip", name, repr(e)[:200])
