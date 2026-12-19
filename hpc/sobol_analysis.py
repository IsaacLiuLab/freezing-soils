"""Estimate first-order and total Sobol indices for the column outputs.

Use --archive to check the published indices from saved scalar outputs.
For new simulations, set SOBOL_N for the rigid model and SOBOL_N_CONF
for the pressure limit. The second defaults to the first, which defaults to 128.

Each estimate uses rows with available outputs from A, B and all seven
hybrids. The n_rows field gives the sample count. Centre A, B and the
hybrids on the pooled mean of A and B before estimating the first-order
index (Saltelli et al. 2010). S1J and ST use squared differences
(Jansen 1999). The 95% intervals use 1000 bootstrap samples of whole
rows. Estimates for the first quarter and half of the rows give the
sample size comparison."""

import json
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd

A_ = Path(__file__).resolve().parents[1] / "analysis"
C = Path(__file__).resolve().parents[1] / "calc" / "results"
sys.path.insert(0, str(A_))
import v7obs as O

N = int(os.environ.get("SOBOL_N", 128))
NCONF = int(os.environ.get("SOBOL_N_CONF", N))
INPUTS = ["omega", "Ks_f", "alpha_f", "kgrain_f", "dn", "dtheta0", "dTcold"]
CASES = {"watanabe_0p46": 48, "zhou_0p325": 72}
MODELS = ["rigid", "conf1MPa"]
MATS = ["A", "B"] + [f"AB{i}" for i in range(7)]


def frost(x, T):
    i = np.flatnonzero((T[:-1] <= 0) & (T[1:] > 0))
    return (
        float(x[i[-1]] - T[i[-1]] * (x[i[-1] + 1] - x[i[-1]]) / (T[i[-1] + 1] - T[i[-1]]))
        if len(i)
        else np.nan
    )


def run_outputs(d, case):
    """Output dictionary of one complete run directory d (None if the run is not complete)."""
    st = d / "status.json"
    t = CASES[case]
    if not (st.exists() and json.loads(st.read_text()).get("complete")):
        return None
    p = np.load(d / f"profile_{t}h.npz")
    x = p["depth_m"]
    dx = x[1] - x[0]
    J = p["J"]
    lq = p["theta_l"] / J
    if case.startswith("watanabe"):
        eu, et = O.watanabe(case, "unfrozen")[0], O.watanabe(case, "total")[0]
    else:
        eu, et = O.zhou(case, t, "unfrozen", x)[0], O.zhou(case, t, "total", x)[0]
    z1, z2 = float(eu.x_m.iloc[0]), float(et.x_m.iloc[0])
    fil = p["capacity_active"].astype(bool) | p["expanded"].astype(bool)
    return dict(
        liquid_z1=float(np.interp(z1, x, lq)),
        liquid_z1_win=float(lq[np.abs(x - z1) <= 0.005].mean()),
        total_z2=float(np.interp(z2, x, p["theta"])),
        top_liquid=float(lq[x < 0.01].mean()),
        peak_pressure_MPa=float(p["reaction_Pa"].max() / 1e6),
        heave_mm=float(np.sum(J - 1) * dx * 1000),
        frost_cm=frost(x, p["T_C"]) * 100,
        filled_cm=float(fil.sum() * dx * 100),
        rmse_liquid=O.rmse(x, lq, eu)[0],
    )


def indices(fA, fB, fAB):
    m = np.mean(np.r_[fA, fB])
    fA, fB, fAB = fA - m, fB - m, [f - m for f in fAB]
    V = np.var(np.r_[fA, fB], ddof=1)
    if not np.isfinite(V) or V <= 0:
        return None
    S1 = np.array([np.mean(fB * (fAB[i] - fA)) / V for i in range(7)])
    S1J = np.array([1 - 0.5 * np.mean((fB - fAB[i]) ** 2) / V for i in range(7)])
    ST = np.array([0.5 * np.mean((fA - fAB[i]) ** 2) / V for i in range(7)])
    return S1, ST, S1J


if __name__ == "__main__":
    if "--archive" in sys.argv:
        folder = A_.parent / "hpc_results" / "analysis" / "sobol640_n512"
        F = pd.read_csv(folder / "outputs.csv", float_precision="round_trip")
    else:
        OUT = A_ / os.environ.get("SOBOL_OUT", "sobol640")
        OUT.mkdir(exist_ok=True)
        rows, status = [], []
        for case in CASES:
            for model in MODELS:
                for mat in MATS:
                    for j in range(N if model == "rigid" else NCONF):
                        o = run_outputs(C / f"sobol640_{case}_{model}_{mat}_{j:04d}", case)
                        status.append(
                            dict(case=case, model=model, matrix=mat, j=j, complete=o is not None)
                        )
                        if o is not None:
                            rows.append(dict(case=case, model=model, matrix=mat, j=j, **o))
        F = pd.DataFrame(rows)
        F.to_csv(OUT / "outputs.csv", index=False)
        S = pd.DataFrame(status)
        S.to_csv(OUT / "status.csv", index=False)
        print("runs complete:", int(S.complete.sum()), "of", len(S))
        print(
            S[~S.complete].groupby(["case", "model", "matrix"]).size().to_string()
            if (~S.complete).any()
            else "no failed runs"
        )
    res = []
    rng = np.random.default_rng(20261006)
    for (case, model), g in F.groupby(["case", "model"]):
        for out in [c for c in F.columns if c not in ("case", "model", "matrix", "j")]:
            W = g.pivot_table(index="j", columns="matrix", values=out)
            W = (
                W.dropna(subset=[m for m in MATS if m in W.columns])
                if all(m in W.columns for m in MATS)
                else W.iloc[0:0]
            )
            if len(W) < 8:
                continue
            fA, fB, fAB = (
                W["A"].to_numpy(),
                W["B"].to_numpy(),
                [W[f"AB{i}"].to_numpy() for i in range(7)],
            )
            est = indices(fA, fB, fAB)
            if est is None:
                continue
            bs = [
                indices(fA[k], fB[k], [f[k] for f in fAB])
                for k in (rng.integers(0, len(W), len(W)) for _ in range(1000))
            ]
            bs = [b for b in bs if b is not None]
            B1, BT, BJ = (np.array([b[q] for b in bs]) for q in range(3))
            for i, c in enumerate(INPUTS):
                res.append(
                    dict(
                        case=case,
                        model=model,
                        output=out,
                        input=c,
                        n_rows=len(W),
                        S1=est[0][i],
                        S1_lo=np.percentile(B1[:, i], 2.5),
                        S1_hi=np.percentile(B1[:, i], 97.5),
                        ST=est[1][i],
                        ST_lo=np.percentile(BT[:, i], 2.5),
                        ST_hi=np.percentile(BT[:, i], 97.5),
                        S1J=est[2][i],
                        S1J_lo=np.percentile(BJ[:, i], 2.5),
                        S1J_hi=np.percentile(BJ[:, i], 97.5),
                    )
                )
            for frac in (4, 2):  # sample-size check on the first N/4 and N/2 rows
                k = W.index[: len(W) // frac]
                e = indices(
                    W.loc[k, "A"].to_numpy(),
                    W.loc[k, "B"].to_numpy(),
                    [W.loc[k, f"AB{i}"].to_numpy() for i in range(7)],
                )
                if e is not None:
                    for i, c in enumerate(INPUTS):
                        res.append(
                            dict(
                                case=case,
                                model=model,
                                output=out,
                                input=c,
                                n_rows=len(k),
                                S1=e[0][i],
                                ST=e[1][i],
                                S1J=e[2][i],
                                subset=f"first 1/{frac}",
                            )
                        )
    R = pd.DataFrame(res)
    if "--archive" in sys.argv:
        stored = pd.read_csv(folder / "indices.csv")
        pd.testing.assert_frame_equal(R, stored, rtol=1e-8, atol=1e-10, check_dtype=False)
        print(f"{len(R)} rows agree with the archived indices.")
        sys.exit(0)
    R.to_csv(OUT / "indices.csv", index=False)
    pd.set_option("display.width", 220)
    full = R[R["subset"].isna()] if "subset" in R else R
    print(
        full.pivot_table(index=["case", "model", "output"], columns="input", values="ST")
        .round(2)
        .to_string()
    )
    print("sum of S1 (Saltelli, centred) / sum of S1 (Jansen) / sum of ST per output:")
    print(full.groupby(["case", "model", "output"])[["S1", "S1J", "ST"]].sum().round(3).to_string())
