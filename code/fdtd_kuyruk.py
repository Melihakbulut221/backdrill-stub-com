"""Run a queue of openEMS via cases inside the VM: python fdtd_kuyruk.py <cases.json> <parallel> <threads>
cases.json: {key: case_dict}. Output: ../sonuclar/fdtd/<key>/{s.npz, meta.json, log.txt}; done keys skipped."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "sonuclar" / "fdtd"
FORCE = False


def one(key, case, threads):
    d = OUT / key
    if (d / "s.npz").exists():
        return key, "skip", 0.0
    if (d / "log.txt").exists() and not FORCE:
        return key, "busy (log.txt exists, another queue runs it)", 0.0
    d.mkdir(parents=True, exist_ok=True)
    c = dict(case, threads=threads)
    t0 = time.time()
    with open(d / "log.txt", "w") as lg:
        p = subprocess.run([sys.executable, str(HERE / "via3d.py"), json.dumps(c), str(d)],
                           stdout=lg, stderr=subprocess.STDOUT)
    return key, ("ok" if p.returncode == 0 and (d / "s.npz").exists() else f"FAIL rc={p.returncode}"), time.time() - t0


if __name__ == "__main__":
    cases = json.load(open(sys.argv[1]))
    par, thr = int(sys.argv[2]), int(sys.argv[3])
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(par) as ex:
        futs = [ex.submit(one, k, c, thr) for k, c in cases.items()]
        for fu in as_completed(futs):
            key, st, t = fu.result()
            print(time.strftime("%H:%M:%S"), key, st, f"{t:.0f}s", flush=True)
