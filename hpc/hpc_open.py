"""Run one 72 h open column with a water supply at the base.

The reference case follows Ming and Li (2015). The bottom pressure head
is -0.5 m. The pressure limit is 0.15 MPa (Eq. 12). Conductivity follows
Eq. 22 with a temperature exponent of -8.

Tasks 0 to 4 use 80, 160, 320, 640 and 1280 cells and a 60 s step limit.
Task 5 halves the step limit on 320 cells. Tasks 6 to 10 vary the pressure
limit, conductivity law, bottom head or porosity on 320 cells.
The solver saves profiles every half hour and skips completed runs."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "calc"
BASE = {
    "initial_step": 0.1,
    "minimum_step": 1e-5,
    "bottom_head": -0.5,
    "conductivity_model": "power_temperature",
    "beta_k": -8.0,
    "p_max": 1.5e5,
}


def job(label, n=320, dt=60, **o):
    d = dict(BASE)
    d.update(o)
    return label, n, dt, {k: v for k, v in d.items() if v is not None}


JOBS = [job("base", n) for n in (80, 160, 320, 640, 1280)] + [
    job("base", 320, 30),
    job("rigid", p_max=None),
    job("p1MPa", p_max=1e6),
    job("mualem", conductivity_model=None, beta_k=None),
    job("head1m", bottom_head=-1.0),
    job("n0315", porosity=0.315),
]

if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isdecimal() or int(sys.argv[1]) >= len(JOBS):
        sys.exit(f"Usage: python hpc/hpc_open.py TASK (0 to {len(JOBS) - 1})")
    label, n, dt, o = JOBS[int(sys.argv[1])]
    tag = f"open_{label}_n{n}_dt{dt:g}"
    st = R / "results" / tag / "status.json"
    if st.exists() and json.loads(st.read_text()).get("complete"):
        print(tag, "skip (complete)")
        sys.exit(0)
    env = {
        **os.environ,
        "SWR_CASE": "ming2015_open",
        "SWR_OVERRIDE": json.dumps(o),
        "SWR_DENSE": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    (R / "results" / tag).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with (R / "results" / tag / "stdout.log").open("w") as f:
        p = subprocess.run(
            [
                sys.executable,
                str(R / "solver" / "multicase_bounded.py"),
                "--cells",
                str(n),
                "--dt",
                str(dt),
                "--hours",
                "72",
                "--tag",
                tag,
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    print(
        tag,
        json.dumps(o),
        "returncode",
        p.returncode,
        "wall",
        round(time.time() - t0),
        "s",
        flush=True,
    )
    sys.exit(p.returncode)
