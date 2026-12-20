"""Run one member of the paired Latin hypercube ensemble on 640 cells.

Each column has 100 samples per model. Task k selects column k // 200,
model (k // 100) % 2 and row k % 100 of calc/uq_design.csv.
Each run has its own log, status file and profiles under calc/results/."""

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import pandas as pd

R = Path(__file__).resolve().parents[1] / "calc"
CASES = ["watanabe_0p31", "watanabe_0p38", "watanabe_0p46", "zhou_0p325"]
MODELS = {"rigid": None, "conf1MPa": 1e6}
HOURS = {"watanabe_0p46": 48, "watanabe_0p31": 48, "watanabe_0p38": 48, "zhou_0p325": 72}
design = pd.read_csv(R / "uq_design.csv")


def solver_settings(tag):
    """Use the Newton tolerance recorded for this 640-cell run in Appendix C."""
    settings = {"initial_step": 0.1, "minimum_step": 1e-5}
    if tag in TOLERANCES:
        settings["newton_tol"] = TOLERANCES[tag]
    return settings


def read_tolerances():
    tolerances = {}
    with (R / "case_overrides.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tag = row["tag"]
            tol = float(row["newton_tol"])
            if tag in tolerances or tol not in (2e-9, 1e-8) or float(row["minimum_step_s"]) != 1e-5:
                raise ValueError(f"Invalid or duplicate solver settings for {tag}")
            tolerances[tag] = tol
    if len(tolerances) != 104:
        raise ValueError("Expected 103 Sobol runs and one Latin hypercube run in case_overrides.csv")
    return tolerances


TOLERANCES = read_tolerances()


def override(case, d, pm):
    P = json.loads((R / "cases" / f"{case}.json").read_text())["parameters"]
    o = dict(
        omega=float(d.omega),
        Ksat=P["Ksat"] * d.Ks_f,
        alpha=P["alpha"] * d.alpha_f,
        k_grain=P["k_grain"] * d.kgrain_f,
        initial_theta=P["initial_theta"] + d.dtheta0,
        coolant_T_C=P["coolant_T_C"] + d.dTcold,
    )
    if case.startswith("watanabe"):
        n = 0.56 + d.dn
        o.update(theta_s=0.617, n_geom=n, n_cap=n, impedance_porosity=n)
    else:
        o.update(porosity=P["porosity"] + d.dn)
    if pm is not None:
        o["p_max"] = pm
    return o


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isdecimal() or int(sys.argv[1]) >= 800:
        sys.exit("Usage: python hpc/hpc_uq640.py TASK (0 to 799)")
    k = int(sys.argv[1])
    case = CASES[k // 200]
    model = list(MODELS)[(k // 100) % 2]
    i = k % 100
    tag = f"uq640_{case}_{model}_{i:03d}"
    st = R / "results" / tag / "status.json"
    if st.exists() and json.loads(st.read_text()).get("complete"):
        print(tag, "skip (complete)")
        sys.exit(0)
    env = {
        **os.environ,
        "SWR_CASE": case,
        "SWR_OVERRIDE": json.dumps({**override(case, design.iloc[i], MODELS[model]), **solver_settings(tag)}),
        "SWR_DENSE": "0",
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
                "640",
                "--dt",
                "15",
                "--hours",
                str(HOURS[case]),
                "--tag",
                tag,
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
        )
    print(tag, "returncode", p.returncode, "wall", round(time.time() - t0), "s", flush=True)
    sys.exit(p.returncode)
