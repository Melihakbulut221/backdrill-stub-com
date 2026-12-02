"""openEMS FDTD model of a (backdrilled) via transition: top coax feed -> via -> inner stripline.

Two boards (lengths in um, z = 0 is the top surface, metal layers are zero-thickness sheets):
  host30  : 30 metal layers, 100 um dielectric each (er 3.4, tan d 0.002 at 53 GHz), routing layer
            L17 at 1.6 mm depth (stripline between L16/L18, b = 200 um), differential pair of vias at
            1.0 mm pitch. Half model with a symmetry wall at y = 0: PEC -> odd (differential) mode,
            PMC -> even mode. Settings follow the 802.3dj Task Force host channel of Mellitz & Gore
            (30 layers, routing depth 1.6 mm, 6 mil stub).
  ippich  : the 8-layer IS415 test vehicle of Ippich (IPC APEX 2013), single-ended via, stripline on
            L3, backdrilled from the bottom towards L3; full model (no symmetry wall: openEMS port
            probes on a PMC wall read zero voltage, so the via axis cannot lie on the wall).
Port 1: 50-ohm air coax on the top surface (stands in for a BGA ball / press-fit or compression-mount
pin). Port 2: stripline on the routing layer, running into PML.

Usage (inside the Lima VM, openEMS venv):  python via3d.py '<json case>' <outdir>
case keys: board, stub (um below the routing-layer sheet, or "tam" = no backdrill), mesh (fine cell,
um), mesh_max, ra (antipad radius), rv (barrel radius), rb_over (backdrill radius - barrel radius),
stub_pad (1 = keep a pad at the stub end), mode (odd|even, host30 only), exc_list, fmax (GHz), endc,
threads, ngv (ippich ground-via count), rgv (ippich ground-via ring radius).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from CSXCAD import ContinuousStructure
from openEMS import openEMS
from openEMS.physical_constants import EPS0

UNIT = 1e-6


def board_def(case):
    b = case.get("board", "host30")
    if b == "host30":
        h = 100.0
        zl = [-(k * h) for k in range(30)]                     # L1..L30
        # alternating stack: even layers (L2, L4, ..., L28) are ground planes, odd inner layers are
        # signal layers that carry no copper in the via field; L17 is the routing layer
        kinds = ["pour"] + ["plane" if k % 2 == 1 else "none" for k in range(1, 29)] + ["pour"]
        if case.get("tum_duzlem"):
            kinds = ["pour"] + ["plane"] * 28 + ["pour"]
        kinds[16] = "sig"                                        # L17
        diel = [(zl[k], zl[k + 1], 3.4) for k in range(29)]
        d = dict(name=b, zl=zl, kinds=kinds, diel=diel, sig=16, tand=0.002, f_tan=53.125e9,
                 rv=125.0, rpad=225.0, w=115.0, h_strip=100.0, yp=500.0, ra=375.0,
                 sym="odd", fmax=120.0, mesh=20.0, mesh_max=60.0,
                 gnd=None,   # set below: ring of return vias (radius rgv) + two trace-flanking stitching vias
                 x=(-1400.0, 2400.0), ymax=1900.0, air_below=400.0, coax_len=1000.0,
                 feed_shift=550.0, meas2=1100.0, meas1_above=250.0)
    elif b == "ippich":
        # dielectric thicknesses from Fig. 4 of Ippich; inner copper (30 um) lumped into the
        # dielectric next to it so that the board is 3.061 mm thick including plating
        t = [218 + 42, 240.5, 240.5, 1448 + 30, 218 + 30, 203 + 30, 218 + 43]   # L3 centred (symmetric stripline probes)
        if case.get("stack") == "v2":
            # outer prepregs are 240 um after lamination (Fig. 4 of Ippich), outer copper 55 um
            t = [240 + 42.5, 240.5, 240.5, 1448 + 30, 218 + 30, 203 + 30, 240 + 42.5]
        er = [3.7, 3.8, 3.7, float(case.get("er_core", 3.8)), 3.7, 3.8, 3.7]
        zl = [0.0]
        for ti in t:
            zl.append(zl[-1] - ti)
        kinds = ["pour", "plane", "sig", "plane", "plane", "none", "plane", "pour"]
        diel = [(zl[k], zl[k + 1], er[k]) for k in range(7)]
        ngv = int(case.get("ngv", 8))
        rgv = float(case.get("rgv", 1500.0))
        ang = np.pi * (np.arange(ngv) + 0.5) / ngv * 2
        gnd = [(rgv * np.cos(a), rgv * np.sin(a)) for a in ang]
        d = dict(name=b, zl=zl, kinds=kinds, diel=diel, sig=2, tand=0.012, f_tan=10e9,
                 rv=150.0, rpad=300.0, w=280.0, h_strip=float(t[1]), yp=0.0, ra=0.5 * 70 * 25.4,
                 sym="none", fmax=45.0, mesh=40.0, mesh_max=110.0, gnd=gnd,
                 x=(-2600.0, 4400.0), ymax=3000.0, air_below=700.0, coax_len=1600.0,
                 feed_shift=900.0, meas2=1800.0, meas1_above=400.0)
    else:
        raise ValueError(b)
    for k in ("rv", "rpad", "ra", "mesh", "mesh_max", "fmax", "ymax"):
        if k in case:
            d[k] = float(case[k])
    if "x" in case:
        d["x"] = tuple(float(v) for v in case["x"])
    if d["gnd"] is None:          # host30 return vias
        rg = float(case.get("rgv", 600.0))
        if case.get("halka", "4") == "6":
            # full ring of 8 positions at 22.5 + k*45 deg, minus those that fall behind the symmetry wall
            ang = np.deg2rad(22.5 + 45.0 * np.arange(8))
            g = [(rg * np.cos(a), d["yp"] + rg * np.sin(a)) for a in ang if d["yp"] + rg * np.sin(a) > d["rv"] + 20]
        else:
            ang = np.deg2rad([45.0, 90.0, 135.0, 180.0])
            g = [(rg * np.cos(a), d["yp"] + rg * np.sin(a)) for a in ang]
        if case.get("fence", 1):
            g += [(x, d["yp"] + rg * np.sin(np.pi / 4)) for x in (1000.0, 1600.0)]
        d["gnd"] = g
    if "mode" in case:
        d["sym"] = case["mode"]
    return d


def build(case, exc):
    B = board_def(case)
    zl, kinds = B["zl"], B["kinds"]
    z_top, z_bot = zl[0], zl[-1]
    z_sig = zl[B["sig"]]
    stub = case.get("stub", 0.0)
    full = stub == "tam"
    z_end = z_bot if full else z_sig - float(stub)
    rv, rpad, ra, yp, w = B["rv"], B["rpad"], B["ra"], B["yp"], B["w"]
    rb = rv + float(case.get("rb_over", 100.0))
    h_mesh, h_max = B["mesh"], B["mesh_max"]
    fmax = B["fmax"] * 1e9
    coax_ro = rv * np.exp(50.0 / 60.0)
    x0, x1 = B["x"]
    ymax = B["ymax"]
    z_min, z_max = z_bot - B["air_below"], B["coax_len"]

    fdtd = openEMS(EndCriteria=float(case.get("endc", 1e-4)), NrTS=int(case.get("nrts", 600000)))
    fdtd.SetGaussExcite(fmax / 2, fmax / 2)
    wall = {"odd": "PEC", "even": "PMC", "none": "PML_8"}[B["sym"]]
    fdtd.SetBoundaryCond(["PML_8", "PML_8", wall, "PML_8", "PML_8", "PML_8"])
    ylo = -B["ymax"] if B["sym"] == "none" else 0.0

    csx = ContinuousStructure()
    fdtd.SetCSX(csx)
    mesh = csx.GetGrid()
    mesh.SetDeltaUnit(UNIT)

    # ---------------- mesh ----------------
    def band(c, r):
        return list(c + h_mesh * np.arange(-np.ceil(r / h_mesh), np.ceil(r / h_mesh) + 1))

    def clean(fill, keep, dmin):
        """Merge lines closer than dmin; 'keep' lines (geometry edges) win over 'fill' lines."""
        pts = sorted([(float(v), 1) for v in keep] + [(float(v), 0) for v in fill])
        out = []
        for v, k in pts:
            if out and v - out[-1][0] < dmin:
                if k and not out[-1][1]:
                    out[-1] = (v, k)
                continue
            out.append((v, k))
        return [v for v, _ in out]

    rr = max(ra, rb, coax_ro) + 2 * h_mesh
    # top pad must stay >= 3 fine cells inside the coax clearance (else mesh edges short it)
    rpad_top = min(rpad, coax_ro - 3 * h_mesh)
    kx = [x0, x1, 0.0, -rv, rv, -rpad, rpad, -ra, ra, -rpad_top, rpad_top, -coax_ro, coax_ro]
    if "ra_adj" in case:
        kx += [-float(case["ra_adj"]), float(case["ra_adj"])]
    ky = [ylo, ymax, yp, yp - rv, yp + rv, yp - ra, yp + ra, yp - rpad_top, yp + rpad_top,
          yp - coax_ro, yp + coax_ro,
          # openEMS 'thirds rule' at the zero-thickness strip edges (1/3 cell inside, 2/3 outside)
          yp - w / 2 + h_mesh / 3, yp - w / 2 - 2 * h_mesh / 3, yp + w / 2 - h_mesh / 3, yp + w / 2 + 2 * h_mesh / 3]
    for gx, gy in B["gnd"]:
        kx += [gx - rv, gx, gx + rv]
        ky += [gy - rv, gy, gy + rv]
    dmin = 0.55 * h_mesh
    xs = [x for x in clean(band(0.0, rr), kx, dmin) if x0 <= x <= x1]
    ys = [y for y in clean(band(yp, rr), ky, dmin) if ylo <= y <= ymax]
    mesh.AddLine("x", xs)
    mesh.AddLine("y", ys)
    mesh.SmoothMeshLines("x", h_max, ratio=1.4)
    mesh.SmoothMeshLines("y", h_max, ratio=1.4)
    # z: every metal layer on a line, each dielectric split into n equal cells (n from the fine
    # cell size); the stub end snaps to the nearest such line (effective stub reported in meta)
    hz = h_mesh * 1.25 if B["name"] == "host30" else h_mesh
    zs = [z_min, z_max]
    for k in range(len(zl) - 1):
        n = max(2, int(round((zl[k] - zl[k + 1]) / hz)))
        zs += list(np.linspace(zl[k], zl[k + 1], n + 1))
    zs += list(np.linspace(0.0, 4 * hz, 5))
    board_lines = np.array(sorted(set(np.round(zs[2:], 6))))
    z_end = z_bot if full else float(board_lines[np.argmin(abs(board_lines - z_end))])
    mesh.AddLine("z", zs)
    mesh.SmoothMeshLines("z", h_max, ratio=1.4)

    # ---------------- materials ----------------
    air = csx.AddMaterial("air", epsilon=1.0)
    pec = csx.AddMetal("pec")
    gndm = csx.AddMetal("gnd")
    strip = csx.AddMetal("strip")
    for i, (za, zb, er) in enumerate(B["diel"]):
        kap = 2 * np.pi * B["f_tan"] * EPS0 * er * B["tand"]
        m = csx.AddMaterial(f"diel{i}", epsilon=er, kappa=kap)
        m.AddBox([x0, ylo, zb], [x1, ymax, za], priority=1)
        # clearance discs live inside the dielectric of the layer below (or above for the bottom)
    diel_at = {}
    for i, (za, zb, er) in enumerate(B["diel"]):
        diel_at[i] = csx.AddMaterial(f"clr{i}", epsilon=er,
                                     kappa=2 * np.pi * B["f_tan"] * EPS0 * er * B["tand"])

    for k, z in enumerate(zl):
        kind = kinds[k]
        if kind in ("sig", "none"):
            continue
        gndm.AddBox([x0, ylo, z], [x1, ymax, z], priority=10)
        if k == 0:
            air.AddCylinder([0, yp, z - 0.5], [0, yp, z + 0.5], coax_ro, priority=20)
        else:
            idx = min(k, len(B["diel"]) - 1) if k < len(zl) - 1 else len(B["diel"]) - 1
            r_k = max(ra, rb)
            if "ra_adj" in case and abs(k - B["sig"]) == 1:     # planes next to the routing layer
                r_k = max(float(case["ra_adj"]), rb if z < z_end else 0.0)
            diel_at[idx].AddCylinder([0, yp, z - 0.5], [0, yp, z + 0.5], r_k, priority=20)
            if case.get("oval", 0) and B["sym"] == "odd":
                # shared (oval) antipad of the differential pair: the slot reaches the symmetry wall
                diel_at[idx].AddBox([-ra, 0, z - 0.5], [ra, yp, z + 0.5], priority=20)

    # signal via barrel + functional pads (no non-functional pads)
    pec.AddCylinder([0, yp, z_top], [0, yp, z_end], rv, priority=50)
    pec.AddCylinder([0, yp, z_top - 0.5], [0, yp, z_top + 0.5], rpad_top, priority=50)
    pec.AddCylinder([0, yp, z_sig - 0.5], [0, yp, z_sig + 0.5], rpad, priority=50)
    if case.get("stub_pad", 0) and not full:
        pec.AddCylinder([0, yp, z_end - 0.5], [0, yp, z_end + 0.5], rpad, priority=50)
    for k_nfp in case.get("nfp_layers", []):      # optional non-functional pads (layer index, 0 = L1)
        z_n = zl[int(k_nfp)]
        if z_n >= z_end:
            pec.AddCylinder([0, yp, z_n - 0.5], [0, yp, z_n + 0.5], rpad, priority=50)
    if full and case.get("bot_pad", 1):
        # a through via that is not back-drilled keeps its pad on the bottom outer layer
        pec.AddCylinder([0, yp, z_bot - 0.5], [0, yp, z_bot + 0.5], rpad, priority=50)
    if not full:   # backdrill hole (air) from the bottom up to the stub end
        air.AddCylinder([0, yp, z_bot - 1.0], [0, yp, z_end], rb, priority=40)

    for gx, gy in B["gnd"]:
        pec.AddCylinder([gx, gy, z_top], [gx, gy, z_bot], rv, priority=50)

    # ---------------- ports ----------------
    ports = []
    ports.append(fdtd.AddCoaxialPort(1, pec, None, [0, yp, z_max], [0, yp, z_top], "z",
                                     rv, coax_ro, coax_ro + 40.0, excite=1 if exc == 1 else 0,
                                     FeedShift=B["feed_shift"],
                                     MeasPlaneShift=B["coax_len"] - B["meas1_above"], priority=60))
    p_start = [x1, yp - w / 2, z_sig]
    p_stop = [0.0, yp + w / 2, z_sig]
    ports.append(fdtd.AddStripLinePort(2, strip, p_start, p_stop, "x", "z", B["h_strip"],
                                       excite=1 if exc == 2 else 0, priority=55,
                                       FeedShift=B["feed_shift"], MeasPlaneShift=B["meas2"]))
    info = dict(z_end=z_end, full=full, coax_ro=coax_ro, B={k: v for k, v in B.items() if k != "gnd"},
                gnd=B["gnd"], meas2_x=x1 - B["meas2"], meas1_z=B["meas1_above"], stub_eff=(None if full else z_sig - z_end))
    return fdtd, csx, ports, info


def run(case, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    B = board_def(case)
    f = np.linspace(0.05e9, B["fmax"] * 1e9, int(case.get("nf", 1200)))
    res, meta = {}, dict(case=case)
    for exc in case.get("exc_list", [1, 2]):
        fdtd, csx, ports, info = build(case, exc)
        sim = outdir / f"sim_e{exc}"
        if case.get("dry"):
            csx.Write2XML(str(outdir / "model.xml"))
            meta["ncell"] = [len(csx.GetGrid().GetLines(d)) for d in "xyz"]
            g = csx.GetGrid()
            dmins = [float(np.min(np.diff(g.GetLines(d)))) for d in "xyz"]
            print("ncell", meta["ncell"], np.prod(meta["ncell"]), "min cell", dmins, "stub_eff", info.get("stub_eff"))
            json.dump(meta, open(outdir / "meta.json", "w"), indent=1, default=str)
            return
        t0 = time.time()
        fdtd.Run(str(sim), cleanup=True, verbose=1, numThreads=int(case.get("threads", 4)))
        meta[f"t_run_{exc}"] = time.time() - t0
        zref = 50.0
        meta["zref"] = zref
        ztl = []
        for p in ports:              # line impedance from the TL probes, before CalcPort overrides it
            p.ReadUIData(str(sim), f)
            ztl.append(np.array(p.Z_ref, dtype=complex) if np.ndim(p.Z_ref) else np.full(len(f), p.Z_ref, complex))
        for p in ports:
            p.CalcPort(str(sim), f, ref_impedance=zref)
        a_inc = ports[exc - 1].uf_inc
        res[f"S1{exc}"] = ports[0].uf_ref / a_inc
        res[f"S2{exc}"] = ports[1].uf_ref / a_inc
        res[f"Z1_e{exc}"] = ztl[0]
        res[f"Z2_e{exc}"] = ztl[1]
        res[f"b1_e{exc}"] = ports[0].beta
        res[f"b2_e{exc}"] = ports[1].beta
        meta["ncell"] = [len(csx.GetGrid().GetLines(d)) for d in "xyz"]
        meta["info"] = info
        for p in sim.glob("*"):          # keep only port probe data
            if p.is_file() and not p.name.startswith("port_"):
                p.unlink()
    np.savez(outdir / "s.npz", f=f, **res)
    json.dump(meta, open(outdir / "meta.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    a = sys.argv[1]
    case = json.load(open(a)) if a.endswith(".json") else json.loads(a)
    run(case, sys.argv[2])
