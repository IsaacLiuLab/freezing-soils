"""Check the wet Watanabe phase boundary and saved water contents."""

import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def check_boundary():
    case = ROOT / "calc/results/v640_watanabe_0p46_p1MPa"
    cfg = json.loads((case / "configuration.json").read_text(encoding="utf-8"))
    os.environ["SWR_CASE"] = cfg["case"]
    os.environ["SWR_OVERRIDE"] = json.dumps(cfg["parameters"])
    sys.path.insert(0, str(ROOT / "calc/solver"))
    for suffix in ("", "_irrev", "_swccdil"):
        solver = importlib.import_module("multicase_bounded" + suffix)
        warm = np.array([[0.561, -0.05 / solver.TS]])
        cold = np.array([[0.561, -1.0 / solver.TS]])
        if solver.admissible(warm):
            raise ValueError(f"{solver.__name__} accepted a negative ice content")
        if not solver.admissible(cold) or not solver.state(cold)["expanded"][0]:
            raise ValueError(f"{solver.__name__} rejected a valid expanded state")


def check_profiles():
    profiles = list((ROOT / "calc/results").glob("v640_*/profile_*.npz"))
    profiles.extend((ROOT / "hpc_results/open").glob("*/profile_*.npz"))
    profiles.extend((ROOT / "analysis/zhou24").glob("*.npz"))
    if not profiles:
        raise FileNotFoundError("No profiles found")
    for path in profiles:
        with np.load(path, allow_pickle=False) as data:
            ice = data["theta"] - data["theta_l"]
            if not np.all(np.isfinite(ice)) or np.min(ice) < -1e-12:
                raise ValueError(f"Invalid water-equivalent ice content in {path}")
    print(f"Checked the phase boundary in three solvers and {len(profiles)} profiles.")


if __name__ == "__main__":
    check_boundary()
    check_profiles()
