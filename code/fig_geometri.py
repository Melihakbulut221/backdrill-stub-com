"""Fig. 1: host-board via geometry (side view through the via axis and top view of the half model)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle

OUT = Path(__file__).resolve().parent.parent / "makale" / "sekiller"
OUT.mkdir(parents=True, exist_ok=True)

H = 100
RV, RPAD, RA, RB = 125, 225, 375, 225
SIG = 16
S = 150            # example residual stub
RG = 600


def side(ax):
    import numpy as np
    zl = [-(k * H) for k in range(30)]
    for k, z in enumerate(zl):
        plane = k in (0, 29) or (k % 2 == 1 and k != SIG)
        if plane:
            ax.plot([-1500, -RA], [z, z], color="0.25", lw=1.2)
            ax.plot([RA, 1500], [z, z], color="0.25", lw=1.2)
    ax.add_patch(Rectangle((-1500, zl[-1]), 3000, -zl[-1], color="#e8dfc8", zorder=0))
    zs = zl[SIG]
    z_end = zs - S
    ax.add_patch(Rectangle((-RV, z_end), 2 * RV, -z_end, color="#b87333", zorder=3))
    ax.add_patch(Rectangle((-RB, zl[-1]), 2 * RB, z_end - zl[-1], color="white", ec="0.4", ls="--", zorder=2))
    ax.plot([0, 1500], [zs, zs], color="#b87333", lw=3, zorder=3)
    ax.plot([-RPAD, RPAD], [0, 0], color="#b87333", lw=3, zorder=4)
    ax.add_patch(Rectangle((-RV, 0), 2 * RV, 400, color="#b87333", zorder=3))
    ax.add_patch(Rectangle((-288 - 40, 0), 40, 400, color="0.4"))
    ax.add_patch(Rectangle((288, 0), 40, 400, color="0.4"))
    for gx in (-RG * np.cos(np.deg2rad(22.5)), RG * np.cos(np.deg2rad(22.5))):
        ax.add_patch(Rectangle((gx - RV, zl[-1]), 2 * RV, -zl[-1], color="0.55", zorder=1, alpha=0.6))
    ax.annotate("", xy=(330, zs), xytext=(330, z_end), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(360, z_end - 120, "residual stub $s$", va="center", fontsize=7)
    ax.text(-200, zl[-1] + 250, "back-drill\nhole", fontsize=7, ha="center")
    ax.text(420, zs + 60, "L17 stripline", fontsize=7)
    ax.text(420, 120, "coax feed (port 1)", fontsize=7)
    ax.text(-1450, zl[1] - 70, "ground planes on even layers", fontsize=6.5)
    ax.text(-RG - 140, -2300, "return\nvias", fontsize=6.5, ha="right")
    ax.set_xlim(-1500, 1500)
    ax.set_ylim(zl[-1] - 50, 450)
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("z (µm)")
    ax.set_title("(a) side view", fontsize=8)


def top(ax):
    import numpy as np
    yp = 500
    ax.axhline(0, color="k", lw=2)
    ax.text(-1350, 40, "symmetry wall (PEC, odd mode)", fontsize=6.5)
    ax.add_patch(Circle((0, yp), RA, fc="#f5f0e0", ec="0.4", ls="--"))
    ax.add_patch(Circle((0, yp), RPAD, fc="#d9a066", ec="none"))
    ax.add_patch(Circle((0, yp), RV, fc="#b87333", ec="none"))
    ax.add_patch(Rectangle((0, yp - 57.5), 2400, 115, color="#b87333"))
    for a in 22.5 + 45 * np.arange(8):
        x, y = RG * np.cos(np.deg2rad(a)), yp + RG * np.sin(np.deg2rad(a))
        if y > RV + 20:
            ax.add_patch(Circle((x, y), RV, fc="0.55", ec="none"))
    ax.text(1200, yp + 120, "to trace (port 2)", fontsize=7)
    ax.set_xlim(-1400, 2400)
    ax.set_ylim(-100, 1900)
    ax.set_aspect("equal")
    ax.set_xlabel("x (µm)")
    ax.set_ylabel("y (µm)")
    ax.set_title("(b) top view (half model)", fontsize=8)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 7.5})
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.9), gridspec_kw=dict(width_ratios=[1.05, 1]))
    side(axs[0])
    top(axs[1])
    fig.tight_layout()
    fig.savefig(OUT / "geometri.pdf")
    fig.savefig(OUT / "geometri.png", dpi=200)
