"""SiCoPR 1.3.0 runner that also prints ERL (the stock CLI prints only COM, VEO, VEC, FOM_ILD, ICN).

python sicopr_kos.py <config.xlsx> <thru.s4p> [--fext f...] [--next n...]
Output lines '  KEY = value' for COM_dB, VEO_mV, VEC_dB, FOM_ILD, ICN_mV, ERL11, ERL22, Z11est, Z22est.
"""
import argparse
import sys
from pathlib import Path

SICOPR = Path(__file__).resolve().parents[2] / "scholar_makale" / "araclar" / "dis" / "SiCoPR"
sys.path.insert(0, str(SICOPR))
import sicopr  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("thru")
ap.add_argument("--fext", nargs="*", default=[])
ap.add_argument("--next", nargs="*", default=[])
a = ap.parse_args()
files = [a.thru] + a.fext + a.next
res = sicopr._run_com(a.config, len(a.fext), len(a.next), files)
if not isinstance(res, list):
    res = [res]
for r in res:
    if r is None:
        continue
    for k in ("COM_dB", "VEO_mV", "VEC_dB", "FOM_ILD", "ICN_mV", "ERL11", "ERL22", "Z11est", "Z22est"):
        v = getattr(r, k, None)
        try:
            print(f"  {k} = {float(v):.6g}")
        except (TypeError, ValueError):
            print(f"  {k} = {v}")
