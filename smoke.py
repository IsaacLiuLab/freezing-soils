"""Run a 32-cell Zhou column from its initial state on every invocation."""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def main():
    results = ROOT / "calc" / "results"
    results.mkdir(exist_ok=True)
    # The solver skips a tag when its status already records a completed run.
    run = Path(tempfile.mkdtemp(prefix="smoke_short_", dir=results))
    print(f"Test files: {run}", flush=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("SWR_")}
    env.update(
        SWR_CASE="zhou_0p325",
        SWR_OVERRIDE=json.dumps({"initial_step": 0.1, "minimum_step": 1e-5}),
    )
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "calc" / "solver" / "multicase_bounded.py"),
            "--cells",
            "32",
            "--dt",
            "15",
            "--hours",
            "0.25",
            "--tag",
            run.name,
        ],
        cwd=ROOT,
        env=env,
        check=True,
    )
    status = json.loads((run / "status.json").read_text(encoding="utf-8"))
    if not status["complete"] or not math.isclose(status["final_hours"], 0.25, abs_tol=1e-8):
        raise RuntimeError(status)
    if status["steps"] < 1 or not math.isfinite(status["max_abs_mass_error_m"]):
        raise RuntimeError(status)
    print(
        f"Zhou at 0.25 h: {status['steps']} steps, "
        f"maximum mass balance error {status['max_abs_mass_error_m']:.3e} m."
    )


if __name__ == "__main__":
    main()
