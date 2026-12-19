"""Repeat one archived closed-column run in a separate output folder."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent / "calc"
runs = {p.parent.name: p for p in (ROOT / "results").glob("v640_*/configuration.json")}
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("run", choices=sorted(runs))
args = parser.parse_args()
cfg = json.loads(runs[args.run].read_text())
tag = "local_" + args.run
folder = ROOT / "results" / tag
if folder.exists():
    sys.exit(f"Output already exists. Move it before running again: {folder}")
env = dict(
    os.environ,
    SWR_CASE=cfg["case"],
    SWR_OVERRIDE=json.dumps(cfg["parameters"]),
    SWR_DENSE="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
)
subprocess.run(
    [
        sys.executable,
        str(ROOT / "solver" / "multicase_bounded.py"),
        "--cells",
        str(cfg["cells"]),
        "--dt",
        str(cfg["dtmax"]),
        "--hours",
        str(cfg["hours"]),
        "--tag",
        tag,
    ],
    cwd=ROOT,
    env=env,
    check=True,
)
if not json.loads((folder / "status.json").read_text())["complete"]:
    sys.exit(f"Incomplete run. See {folder}")
print(folder)
