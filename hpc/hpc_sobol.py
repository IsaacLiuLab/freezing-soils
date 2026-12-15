"""UVA HPC (SLURM array) driver for the Sobol (Saltelli) runs on the reference mesh (640 cells, dt_max 15 s, initial_step 0.1 s,
minimum_step 1e-5 s; same solver and input mapping as the ensemble, hpc/hpc_uq640.py).
Task id k in [0, 2 * 2 * 9 * N): j = k % N, then matrix (A, B, AB0..AB6), variant (rigid, conf1MPa) and column (Watanabe 0.46 at 48 h,
Zhou 0.325 at 72 h). AB_i is A with input i taken from B. N from the environment (SOBOL_N, default 128).
Output calc/results/sobol640_<case>_<model>_<matrix>_<j>/. After a complete run the rejected-step snapshots are packed into
rejected_step_npz.tar (checked, then the loose files removed) to limit the file count; failed runs are left untouched.
No automatic retry.  Usage: python hpc_sobol.py <task_id>"""
import json, os, subprocess, sys, tarfile, time
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hpc_uq640 import R, NUM, override
INPUTS = ["omega", "Ks_f", "alpha_f", "kgrain_f", "dn", "dtheta0", "dTcold"]
CASES = ["watanabe_0p46", "zhou_0p325"]; MODELS = {"rigid": None, "conf1MPa": 1e6}; MATS = ["A", "B"] + [f"AB{i}" for i in range(7)]
HOURS = {"watanabe_0p46": 48, "zhou_0p325": 72}
N = int(os.environ.get("SOBOL_N", 128))
design = pd.read_csv(R / "sobol_design.csv")

def task(k):
    j = k % N; r = k // N; mat = MATS[r % 9]; r //= 9; model = list(MODELS)[r % 2]; case = CASES[r // 2]
    a = design.loc[j, [f"A_{c}" for c in INPUTS]].to_numpy(float); b = design.loc[j, [f"B_{c}" for c in INPUTS]].to_numpy(float)
    x = b if mat == "B" else a.copy()
    if mat.startswith("AB"): x[int(mat[2:])] = b[int(mat[2:])]
    return case, model, mat, j, pd.Series(dict(zip(INPUTS, x)))

def pack(d):
    files = sorted(d.glob("rejected_step_*.npz"))
    if not files: return 0
    with tarfile.open(d / "rejected_step_npz.tar", "w") as t:
        for f in files: t.add(f, arcname=f.name)
    with tarfile.open(d / "rejected_step_npz.tar") as t:
        assert sorted(t.getnames()) == sorted(f.name for f in files)
    for f in files: f.unlink()
    return len(files)

def run(k):
    case, model, mat, j, row = task(k)
    tag = ("smoke_" if os.environ.get("SOBOL_SMOKE_HOURS") else "") + f"sobol640_{case}_{model}_{mat}_{j:04d}"   # smoke runs never mark real tags complete
    d = R / "results" / tag; st = d / "status.json"
    if st.exists() and json.loads(st.read_text()).get("complete"):
        print(tag, "skip (complete)"); return 0
    hours = os.environ.get("SOBOL_SMOKE_HOURS", str(HOURS[case]))          # smoke test only
    env = {**os.environ, "SWR_CASE": case, "SWR_OVERRIDE": json.dumps({**override(case, row, MODELS[model]), **NUM}), "SWR_DENSE": "0",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    d.mkdir(parents=True, exist_ok=True); t0 = time.time()
    with (d / "stdout.log").open("w") as f:
        p = subprocess.run([sys.executable, str(R / "solver" / "multicase_bounded.py"), "--cells", "640", "--dt", "15", "--hours", hours, "--tag", tag],
                           env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
    ok = st.exists() and json.loads(st.read_text()).get("complete")
    n = pack(d) if ok else 0
    print(tag, "returncode", p.returncode, "complete", ok, "packed", n, "wall", round(time.time() - t0), "s", flush=True)
    return p.returncode

if __name__ == "__main__":
    sys.exit(run(int(sys.argv[1])))
