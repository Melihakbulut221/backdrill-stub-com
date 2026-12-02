"""Merge two single-excitation runs (exc 1 and exc 2) into one full two-port run directory.
python birlestir.py <exc1 key> <exc2 key> <out key>"""
import json
import sys
from pathlib import Path

import numpy as np

FD = Path(__file__).resolve().parent.parent / "sonuclar" / "fdtd"
a, b, o = sys.argv[1:4]
za, zb = np.load(FD / a / "s.npz"), np.load(FD / b / "s.npz")
assert np.allclose(za["f"], zb["f"])
out = {k: za[k] for k in za.files}
out.update({k: zb[k] for k in zb.files if k.endswith("2") or k.endswith("_e2")})
(FD / o).mkdir(exist_ok=True)
np.savez(FD / o / "s.npz", **out)
meta = json.load(open(FD / a / "meta.json"))
meta["merged_from"] = [a, b]
json.dump(meta, open(FD / o / "meta.json", "w"), indent=1)
print(sorted(out))
