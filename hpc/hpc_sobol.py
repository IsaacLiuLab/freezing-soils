"""Run a Saltelli sample for Watanabe (48 h) or Zhou (72 h).

The sample index varies fastest, followed by the matrix (A, B, AB0 to
AB6), the model (rigid or 1 MPa) and the column. ABi takes column i
from B and the other six from A. SOBOL_N defaults to 128.

The grid has 640 cells and a 15 s time step limit. After a successful
run the driver archives rejected steps in rejected_step_npz.tar.
Failed runs retain their individual snapshots."""

import json
import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hpc_uq640 import R, override, solver_settings

INPUTS = ["omega", "Ks_f", "alpha_f", "kgrain_f", "dn", "dtheta0", "dTcold"]
CASES = ["watanabe_0p46", "zhou_0p325"]
MODELS = {"rigid": None, "conf1MPa": 1e6}
MATS = ["A", "B"] + [f"AB{i}" for i in range(7)]
HOURS = {"watanabe_0p46": 48, "zhou_0p325": 72}
N = int(os.environ.get("SOBOL_N", 128))
design = pd.read_csv(R / "sobol_design.csv")


def task(k):
    if not 1 <= N <= len(design):
        raise ValueError(f"SOBOL_N must be between 1 and {len(design)}")
    task_count = len(CASES) * len(MODELS) * len(MATS) * N
    if not 0 <= k < task_count:
        raise ValueError(f"Task index must be between 0 and {task_count - 1}")
    j = k % N
    r = k // N
    mat = MATS[r % 9]
    r //= 9
    model = list(MODELS)[r % 2]
    case = CASES[r // 2]
    a = design.loc[j, [f"A_{c}" for c in INPUTS]].to_numpy(float)
    b = design.loc[j, [f"B_{c}" for c in INPUTS]].to_numpy(float)
    x = b if mat == "B" else a.copy()
    if mat.startswith("AB"):
        x[int(mat[2:])] = b[int(mat[2:])]
    return case, model, mat, j, pd.Series(dict(zip(INPUTS, x)))


def pack(d):
    files = sorted(d.glob("rejected_step_*.npz"))
    if not files:
        return 0
    with tarfile.open(d / "rejected_step_npz.tar", "w") as t:
        for f in files:
            t.add(f, arcname=f.name)
    with tarfile.open(d / "rejected_step_npz.tar") as t:
        if sorted(t.getnames()) != sorted(f.name for f in files):
            raise OSError(f"Rejected-step archive is incomplete in {d}")
    for f in files:
        f.unlink()
    return len(files)


def run(k):
    case, model, mat, j, row = task(k)
    tag = f"sobol640_{case}_{model}_{mat}_{j:04d}"
    settings = solver_settings(tag)
    if os.environ.get("SOBOL_SMOKE_HOURS"):
        tag = "smoke_" + tag
    d = R / "results" / tag
    st = d / "status.json"
    if st.exists() and json.loads(st.read_text()).get("complete"):
        print(tag, "skip (complete)")
        return 0
    hours = os.environ.get("SOBOL_SMOKE_HOURS", str(HOURS[case]))  # smoke test only
    env = {
        **os.environ,
        "SWR_CASE": case,
        "SWR_OVERRIDE": json.dumps({**override(case, row, MODELS[model]), **settings}),
        "SWR_DENSE": "0",
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with (d / "stdout.log").open("w") as f:
        p = subprocess.run(
            [
                sys.executable,
                str(R / "solver" / "multicase_bounded.py"),
                "--cells",
                "640",
                "--dt",
                "15",
                "--hours",
                hours,
                "--tag",
                tag,
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    ok = st.exists() and json.loads(st.read_text()).get("complete")
    n = pack(d) if ok else 0
    print(
        tag,
        "returncode",
        p.returncode,
        "complete",
        ok,
        "packed",
        n,
        "wall",
        round(time.time() - t0),
        "s",
        flush=True,
    )
    return p.returncode or (0 if ok else 1)


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isdecimal():
        sys.exit("Usage: python hpc/hpc_sobol.py TASK")
    sys.exit(run(int(sys.argv[1])))
