"""Compare the four-point face rule with a dense scan in the wet Zhou column."""

import json
import os
from pathlib import Path
import sys

import numpy as np


def main():
    calc = Path(__file__).resolve().parents[1] / "calc"
    case = calc / "results" / "v640_zhou_0p325_p1MPa"
    config = json.loads((case / "configuration.json").read_text(encoding="utf-8"))
    os.environ["SWR_CASE"] = config["case"]
    os.environ["SWR_OVERRIDE"] = json.dumps(config["parameters"])
    sys.path.insert(0, str(calc / "solver"))
    import multicase_bounded as model

    # The face between cells 20 and 21 lies across the onset of pore expansion.
    with np.load(case / "profile_24h.npz", allow_pickle=False) as p:
        theta, temp, h, stretch = (p[k][19:21] for k in ("theta", "T_C", "h", "J"))
        archived = p["water_flux_m_s"][20]
    dx = model.P["length"] / config["cells"]
    gradient = model.P["gravity_component"] - (h[1] - h[0]) / (dx * stretch.mean())
    if not (theta[0] > theta[1] and gradient > 0):
        raise ValueError("Expected the upper cell to be wetter and flow to be downward.")
    k4 = model.godunov_mobility(theta[:1], theta[1:], temp[:1], temp[1:], gradient)[0]
    np.testing.assert_allclose(k4 * gradient, archived, rtol=1e-9, atol=0, equal_nan=False)

    tc = temp.mean()
    grid = np.linspace(theta[1], theta[0], 100001)
    conductivity = model.phase(grid, tc)[6]
    peak = np.argmax(conductivity)
    kscan = conductivity[peak]
    if not (0 < peak < len(grid) - 1 and 0 < k4 < kscan):
        raise ValueError("The archived example no longer brackets a missed interior maximum.")
    print(f"Four-point K = {k4:.6g} m/s")
    print(f"Scan maximum K = {kscan:.6g} m/s at theta = {grid[peak]:.8f}")
    print(f"Absolute flux difference = {(kscan - k4) * gradient:.6g} m/s")


if __name__ == "__main__":
    main()
