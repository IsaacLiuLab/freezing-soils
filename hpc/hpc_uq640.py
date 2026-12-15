"""UVA HPC (SLURM array) driver for the paired Latin-hypercube ensemble on the reference mesh.
Input design: calc/uq_design.csv. Grid: 640 cells, dt_max 15 s, initial_step 0.1 s,
minimum_step 1e-5 s. Output calc/results/uq640_<case>_<model>_<i>/ (status.json, profile_<t>h.npz, stdout.log).
Task id k in [0, 800): case = CASES[k // 200], model = MODELS[(k // 100) % 2], sample = k % 100.
A failed run keeps its directory and status.json; there is no automatic retry.
Usage: python hpc_uq640.py <task_id>"""
import json, os, subprocess, sys, time
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parents[1] / "calc"
CASES = ["watanabe_0p31", "watanabe_0p38", "watanabe_0p46", "zhou_0p325"]
MODELS = {"rigid": None, "conf1MPa": 1e6}
HOURS = {"watanabe_0p46": 48, "watanabe_0p31": 48, "watanabe_0p38": 48, "zhou_0p325": 72}
NUM = {"initial_step": 0.1, "minimum_step": 1e-5}
design = pd.read_csv(R / "uq_design.csv")

def override(case, d, pm):                      # identical to calc/uq_run.py
    P = json.loads((R / "cases" / f"{case}.json").read_text())["parameters"]
    o = dict(omega=float(d.omega), Ksat=P["Ksat"] * d.Ks_f, alpha=P["alpha"] * d.alpha_f, k_grain=P["k_grain"] * d.kgrain_f,
             initial_theta=P["initial_theta"] + d.dtheta0, coolant_T_C=P["coolant_T_C"] + d.dTcold)
    if case.startswith("watanabe"):
        n = 0.56 + d.dn; o.update(theta_s=0.617, n_geom=n, n_cap=n, impedance_porosity=n)
    else:
        o.update(porosity=P["porosity"] + d.dn)
    if pm is not None:
        o["p_max"] = pm
    return o

if __name__ == "__main__":
    k = int(sys.argv[1]); case = CASES[k // 200]; model = list(MODELS)[(k // 100) % 2]; i = k % 100
    tag = f"uq640_{case}_{model}_{i:03d}"; st = R / "results" / tag / "status.json"
    if st.exists() and json.loads(st.read_text()).get("complete"):
        print(tag, "skip (complete)"); sys.exit(0)
    env = {**os.environ, "SWR_CASE": case, "SWR_OVERRIDE": json.dumps({**override(case, design.iloc[i], MODELS[model]), **NUM}), "SWR_DENSE": "0",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    (R / "results" / tag).mkdir(parents=True, exist_ok=True); t0 = time.time()
    with (R / "results" / tag / "stdout.log").open("w") as f:
        p = subprocess.run([sys.executable, str(R / "solver" / "multicase_bounded.py"), "--cells", "640", "--dt", "15", "--hours", str(HOURS[case]), "--tag", tag],
                           env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
    print(tag, "returncode", p.returncode, "wall", round(time.time() - t0), "s", flush=True)
    sys.exit(p.returncode)
