"""Run 802.3dj COM (SiCoPR 1.3.0, CA/KR config of the earlier papers) for via-stub channels.

python com_is.py <jobs.json> [workers]
job = {key, ctx: 'bare'|'tf', L_in, tx: <via run dir>, rx: <via run dir>, seg_in (tf only)}
  bare : Tx pkg | via_tx - trace(L_in) - via_rx | Rx pkg; no crosstalk.
  tf   : the Akinwale 802.3dj CR channel (VendorX, 22 dB cable; its 5 aggressors) extended at the
         receive side by a host segment via_tx - trace(seg_in) - via_rx (as in fext_makale/tf_deney.py);
         every aggressor reaches the receiver through the same segment.
Result -> ../sonuclar/com/<key>.json
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import skrf as rf

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import kanal as K  # noqa: E402

import re  # noqa: E402
import subprocess  # noqa: E402

PY = ROOT / "scholar_makale" / "araclar" / ".venv" / "bin" / "python"
CONFIG = (ROOT / "scholar_makale" / "araclar" / "dis" / "SiCoPR" / "examples" / "akinwale_CR_22dB_VendorX"
          / "config_com_dj_200G_CAKR_178_PKGA_06_2_2025__Case1.xlsx")


class CK:
    """SiCoPR via sicopr_kos.py (prints ERL too)."""
    @staticmethod
    def run(thru, fext=(), nxt=(), workdir=None, timeout=7200):
        cmd = [str(PY), str(HERE / "sicopr_kos.py"), str(CONFIG), str(thru)]
        if fext:
            cmd += ["--fext", *map(str, fext)]
        if nxt:
            cmd += ["--next", *map(str, nxt)]
        p = subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, timeout=timeout)
        out = p.stdout + p.stderr
        vals = {}
        for k in ("COM_dB", "VEO_mV", "VEC_dB", "FOM_ILD", "ICN_mV", "ERL11", "ERL22", "Z11est", "Z22est"):
            m = re.findall(rf"^\s*{k} = ([-+\w.]+)", out, re.M)
            if m:
                try:
                    vals[k] = float(m[-1])
                except ValueError:
                    pass
        if "COM_dB" not in vals:
            raise RuntimeError(f"COM not found for {thru}:\n{out[-3000:]}")
        return vals, out, cmd

OUT = HERE.parent / "sonuclar" / "com"
TMP = HERE.parent / "sonuclar" / "tmp"
TF = ROOT / "scholar_makale" / "araclar" / "veri_ieee" / "akinwale_3dj_01_2311"
PFX = "Tx_PCB_4dB_OSFP_22dB_OSFP_4dB_PCB_Rx_TP0_TP5_VendorX_"
XT = ["xtalk1_Fext", "xtalk2_Fext", "xtalk3_Fext", "xtalk4_Next", "xtalk5_Next"]
ORDER = [0, 2, 1, 3]


def _c(S):
    return S[..., ORDER, :][..., :, ORDER]


def load_tf(name, f=K.F):
    n = rf.Network(str(TF / f"{PFX}{name}.s4p"))
    assert np.allclose(n.f[1:], f)
    return n.s[1:]


def casc4(Sa, Sb, f=K.F):
    a = rf.Network(frequency=rf.Frequency.from_f(f, unit="hz"), s=_c(Sa), z0=50)
    b = rf.Network(frequency=rf.Frequency.from_f(f, unit="hz"), s=_c(Sb), z0=50)
    return _c((a ** b).s)


def via(d):
    p = Path(d)
    if not p.is_absolute():
        p = HERE.parent / "sonuclar" / "fdtd" / d
    return K.load_via(p)


def run_job(job):
    fo = OUT / f"{job['key']}.json"
    if fo.exists():
        return job["key"], json.load(open(fo))
    t0 = time.time()
    d = TMP / job["key"]
    d.mkdir(parents=True, exist_ok=True)
    vt, vr = via(job["tx"]), via(job["rx"])
    if job["ctx"] == "bare":
        seg = K.host_channel(vt, vr, job["L_in"] * K.IN)
        thru = K.write_s4p(d / "thru.s4p", K.se4(seg))
        vals, out, _ = CK.run(thru, workdir=d)
    elif job["ctx"] == "tf":
        seg4 = K.se4(K.host_channel(vt, vr, job["seg_in"] * K.IN))
        thru = K.write_s4p(d / "thru.s4p", casc4(load_tf("thru1"), seg4))
        fx, nx = [], []
        for x in XT:
            fn = K.write_s4p(d / f"{x}.s4p", casc4(load_tf(x), seg4))
            (fx if "Fext" in x else nx).append(fn)
        vals, out, _ = CK.run(thru, fext=fx, nxt=nx, workdir=d)
    else:
        raise ValueError(job["ctx"])
    # also keep |Sdd21|, |Sdd11| of the assembled host segment at a few frequencies
    if "ERL11" in vals and "ERL22" in vals:
        vals["ERL_dB"] = min(vals["ERL11"], vals["ERL22"])
    res = dict(job=job, com=vals, t=time.time() - t0)
    (d / "com_log.txt").write_text(out)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(fo, "w"), indent=1)
    shutil.copy(d / "com_log.txt", OUT / f"{job['key']}.log")
    shutil.rmtree(d, ignore_errors=True)
    return job["key"], res


if __name__ == "__main__":
    jobs = json.load(open(sys.argv[1]))
    nw = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    OUT.mkdir(parents=True, exist_ok=True)
    def ready(j):
        return all((HERE.parent / "sonuclar" / "fdtd" / j[x] / "s.npz").exists() for x in ("tx", "rx"))
    todo = [j for j in jobs if not (OUT / f"{j['key']}.json").exists() and ready(j)
            and not (TMP / j["key"]).exists()]          # TMP dir = running in another process
    print(f"{len(todo)} / {len(jobs)} jobs to run", flush=True)
    with ProcessPoolExecutor(nw) as ex:
        futs = {ex.submit(run_job, j): j["key"] for j in todo}
        for fu in as_completed(futs):
            try:
                k, r = fu.result()
                print(k, r["com"].get("COM_dB"), r["com"].get("ERL_dB"), f"{r['t']:.0f}s", flush=True)
            except Exception as e:  # noqa: BLE001
                print("FAIL", futs[fu], repr(e)[:500], flush=True)
