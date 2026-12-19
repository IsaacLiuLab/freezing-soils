"""Refine the conduction benchmark in space and time.

The maximum time step scales with cell width, from 240 s at 25 cells."""

import json
import os
import subprocess
import sys
import time
import concurrent.futures
from pathlib import Path

R = Path(__file__).resolve().parents[1]
MESH = {25: 240.0, 50: 120.0, 100: 60.0, 200: 30.0, 400: 15.0, 800: 7.5}


def run(n):
    tag = f"similarity_n{n}"
    st = R / "results" / tag / "status.json"
    if st.exists() and json.loads(st.read_text()).get("complete"):
        return tag, "skip"
    env = {
        **os.environ,
        "SWR_CASE": "similarity_benchmark",
        "SWR_OVERRIDE": "{}",
        "SWR_DENSE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    }
    t0 = time.time()
    (R / "results" / tag).mkdir(parents=True, exist_ok=True)
    with (R / "results" / tag / "stdout.log").open("w") as f:
        p = subprocess.run(
            [
                sys.executable,
                str(R / "solver" / "multicase_analytic_centered.py"),
                "--cells",
                str(n),
                "--dt",
                str(MESH[n]),
                "--hours",
                "96",
                "--tag",
                tag,
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    return tag, p.returncode, round(time.time() - t0)


if __name__ == "__main__":
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for r in ex.map(run, sorted(MESH, reverse=True)):
            print(r, flush=True)
            if r[1] not in (0, "skip"):
                failed.append(r[0])
    if failed:
        sys.exit("Failed meshes: " + ", ".join(failed))
