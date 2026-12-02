"""PEC connectivity check of a via3d case (run inside the VM): the signal net (coax inner conductor,
barrel, strip) must not touch the ground net on the FDTD grid. openEMS assigns a mesh edge to a
metal by its geometry, so gaps narrower than a cell can short; this catches that.

python pec_kontrol.py '<json case>'  -> prints OK / SHORT and the first edges of the shorting path.
"""
import base64
import json
import os
import re
import sys
import tempfile
import zlib

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra

import via3d as V


def read_vtp(fn):
    s = open(fn).read()
    arrs = re.findall(r'<DataArray type="(\w+)" Name="(\w+)"[^>]*format="binary"[^>]*>\s*([A-Za-z0-9+/=\s]+?)\s*</DataArray>', s)
    out = {}
    for ty, name, txt in arrs:
        txt = "".join(txt.split())
        nb = np.frombuffer(base64.b64decode(txt[:8])[:4], dtype=np.uint32)[0]
        hlen = (3 + nb) * 4
        b64h = ((hlen + 2) // 3) * 4
        hdr = np.frombuffer(base64.b64decode(txt[:b64h])[:hlen], dtype=np.uint32)
        comp = base64.b64decode(txt[b64h:])
        raw, p = b"", 0
        for c in hdr[3:]:
            raw += zlib.decompress(comp[p:p + c]); p += c
        out[name] = np.frombuffer(raw, dtype={"Float32": np.float32, "Int64": np.int64, "Int32": np.int32}[ty])
    return out


def check(case):
    fdtd, csx, ports, info = V.build(case, 1)
    d = tempfile.mkdtemp(prefix="pec_")
    fdtd.SetNumberOfTimeSteps(2)
    fdtd.Run(d, cleanup=True, verbose=0, debug_PEC=True, numThreads=2)
    a = read_vtp(os.path.join(d, "PEC_dump.vtp"))
    P = a["Points"].reshape(-1, 3) / V.UNIT if a["Points"].max() < 1 else a["Points"].reshape(-1, 3)
    if np.abs(P).max() < 1.0:          # points in metres
        P = P * 1e6
    u, inv = np.unique(np.round(P, 2), axis=0, return_inverse=True)
    e = inv[a["connectivity"]].reshape(-1, 2)
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(u), len(u))).tocsr()
    nc, lab = connected_components(A, directed=False)
    B = info["B"]
    yp = B["yp"]
    sig = np.argmin(((u - np.array([0.0, yp, B["coax_len"] * 0.5])) ** 2).sum(1))
    gnd = np.argmin(((u - np.array([B["x"][1] - 100.0, B["ymax"] - 100.0, B["zl"][1]])) ** 2).sum(1))
    ok = lab[sig] != lab[gnd]
    res = dict(ok=bool(ok), sig_pt=u[sig].tolist(), gnd_pt=u[gnd].tolist(), ncomp=int(nc))
    if not ok:
        dist, pred = dijkstra(A, directed=False, indices=sig, return_predecessors=True)
        path = [gnd]
        while path[-1] != sig:
            path.append(pred[path[-1]])
        pts = u[path[::-1]]
        r = np.hypot(pts[:, 0], pts[:, 1] - yp)
        k = int(np.argmax(r > max(B["rv"], 1.0) * 1.01 + 0 * r))
        res["path_near_break"] = pts[max(0, k - 3):k + 6].tolist()
    return res


if __name__ == "__main__":
    c = json.loads(sys.argv[1])
    print(json.dumps(check(c)))
