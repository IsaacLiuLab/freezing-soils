"""Check the ice and water errors at 24 h in the wetter Zhou column."""

from pathlib import Path

import numpy as np
import pandas as pd

import v7obs as obs


HERE = Path(__file__).resolve().parent
CASE = "zhou_0p325"
MESHES = (160, 320, 640, 1280)
MODELS = ("rigid", "p1MPa")


def compare(row):
    path = HERE / "zhou24" / f"{row.model}_{row.cells}.npz"
    with np.load(path, allow_pickle=False) as archive:
        profile = {key: archive[key] for key in ("depth_m", "gas", "J", "theta", "theta_l")}
    for key, field in profile.items():
        if field.shape != (row.cells,) or not np.isfinite(field).all():
            raise ValueError(f"{path.name}: invalid {key}")

    x = profile["depth_m"]
    if np.any(np.diff(x) <= 0) or np.any(profile["J"] <= 0):
        raise ValueError(f"{path.name}: invalid cell geometry")

    saturated = x[profile["gas"] <= 1e-9]
    if len(saturated) != row.saturated_cells:
        raise ValueError(f"{path.name}: saturated cell count differs")
    bottom_mm = 1000 * saturated.max() if saturated.size else 0.0
    np.testing.assert_allclose(bottom_mm, row.saturated_zone_bottom_mm, atol=1e-10, rtol=1e-9)

    # Ice is reported as equivalent water per unit initial volume.
    values = {
        "total": profile["theta"],
        "unfrozen": profile["theta_l"] / profile["J"],
        "ice": profile["theta"] - profile["theta_l"],
    }
    scores = {}
    for field, prediction in values.items():
        measured, _ = obs.zhou(CASE, 24, field, x)
        score, count = obs.rmse(x, prediction, measured)
        if not count or not np.isfinite(score):
            raise ValueError(f"{path.name}: no valid comparison for {field}")
        reference = getattr(row, "rmse_" + field)
        np.testing.assert_allclose(
            score,
            reference,
            rtol=1e-9,
            atol=1e-10,
            equal_nan=False,
            err_msg=f"{path.name}: {field} RMSE",
        )
        scores[field] = score
    return scores["ice"]


def main():
    table = pd.read_csv(HERE / "rmse_vs_mesh_zhou24.csv")
    pairs = {(model, n) for model in MODELS for n in MESHES}
    if (
        len(table) != len(pairs)
        or set(zip(table.model, table.cells)) != pairs
        or not (table.case == CASE).all()
        or not (table.time_h == 24).all()
    ):
        raise ValueError("Expected both models on four meshes for Zhou at 24 h.")

    ice = {(r.model, r.cells): compare(r) for r in table.itertuples()}
    print("Ice content RMSE at 24 h (water equivalent)")
    print("Cells      Rigid      1 MPa")
    for n in MESHES:
        print(f"{n:5d}   {ice['rigid', n]:8.6f}   {ice['p1MPa', n]:8.6f}")


if __name__ == "__main__":
    main()
