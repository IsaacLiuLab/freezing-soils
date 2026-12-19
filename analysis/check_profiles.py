"""Recalculate the closed-column errors from the stored profiles and digitized data."""

from pathlib import Path

import numpy as np
import pandas as pd

import v7obs as obs

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "calc" / "results"


def errors(row):
    case, hour, var = row.case, row.time_h, row.variable
    scores = []
    for mode in ("rigid", "p1MPa"):
        folder = RESULTS / f"v640_{case}_{mode}"
        with np.load(folder / f"profile_{hour:g}h.npz") as s:
            x = s["depth_m"]
            if case == "mizoguchi":
                data, curve = obs.mizoguchi(hour)
                score, n = obs.slice_rmse(x, s["theta"], data, 0.2)
            else:
                if case.startswith("watanabe"):
                    data, curve = obs.watanabe(case, var)
                else:
                    data, curve = obs.zhou(case, hour, var, x)
                fields = {
                    "total": s["theta"],
                    "unfrozen": s["theta_l"] / s["J"],
                    "ice": s["theta"] - s["theta_l"],
                    "temperature": s["T_C"],
                }
                score, n = obs.rmse(x, fields[var], data)
            if n != row.n:
                raise ValueError((case, hour, var, n, row.n))
            scores.append(score)
    within = data.x_m.between(curve.x_m.min(), curve.x_m.max())
    scores.append(obs.rmse(curve.x_m, curve.value, data[within])[0])
    return scores


if __name__ == "__main__":
    table = pd.read_csv(HERE / "validation_rmse.csv")
    subset = table[table.case != "jame_test9"]
    keys = ["case", "time_h", "variable"]
    if len(subset) != 25 or subset.duplicated(keys).any():
        raise ValueError("Expected 25 distinct closed-column comparisons.")
    for row in subset.itertuples():
        expected = [row.rmse_rigid, row.rmse_1MPa, row.rmse_published]
        np.testing.assert_allclose(
            errors(row),
            expected,
            equal_nan=False,
            rtol=1e-9,
            atol=1e-10,
            err_msg=f"{row.case}, {row.time_h} h, {row.variable}",
        )
    print(f"{len(subset)} rows agree for both variants and the published curves.")
    print("Jame test 9 is excluded because the thesis profiles are absent.")
