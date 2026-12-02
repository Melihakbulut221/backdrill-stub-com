"""COM job lists for the via-stub study -> ../sonuclar/isler/com_*.json

ana   : bare host channel (via - trace - via), both vias with the same stub, L = 3, 8, 13 in
tf    : Akinwale CR channel + receive-side host segment (via - 1 in - via), same stub on both vias
izgara: 8-in bare channel, 5 x 5 grid of (s_tx, s_rx) for the additivity test (H7)
"""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "sonuclar" / "isler"
STUBS = [0, 50, 100, 150, 200, 300, 400, 600, 800, "tam"]
GRID = [0, 100, 200, 300, 400]


def k(s):
    return f"h_s{s}"


ana = [dict(key=f"bare_L{L}_s{s}", ctx="bare", L_in=L, tx=k(s), rx=k(s)) for L in (3, 8, 13) for s in STUBS]
tf = [dict(key=f"tf_s{s}", ctx="tf", seg_in=1.0, tx=k(s), rx=k(s)) for s in STUBS]
izg = [dict(key=f"bare_L8_t{a}_r{b}", ctx="bare", L_in=8, tx=k(a), rx=k(b))
       for a in GRID for b in GRID if a != b]
for name, jobs in [("com_ana", ana), ("com_tf", tf), ("com_izgara", izg)]:
    json.dump(jobs, open(OUT / f"{name}.json", "w"), indent=1)
    print(name, len(jobs))
