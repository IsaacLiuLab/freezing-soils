"""Check the archived column results and an optional 72 h calculation."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
TAG = "open_base_n640_dt60"
FIELDS = ("theta", "theta_l", "T_C", "J")


def read_column(folder):
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    if not status["complete"] or status["final_hours"] != 72:
        raise ValueError(f"Expected a completed 72 h run in {folder}")
    with np.load(folder / "profile_72h.npz", allow_pickle=False) as data:
        fields = {key: data[key] for key in FIELDS}
    for key, values in fields.items():
        if values.shape != (640,) or not np.isfinite(values).all():
            raise ValueError(f"{folder}: expected 640 finite values for {key}")

    # Each cell initially occupies 1/640 of the 100 mm column.
    heave = 100.0 * np.mean(fields["J"] - 1.0)
    reported = status["final_heave_m"] * 1000
    if not np.isfinite(reported) or abs(heave - reported) >= 1e-8 or abs(heave - 2.4) > 0.05:
        raise ValueError(f"{folder}: inconsistent heave ({heave:.10f} mm)")
    return heave, fields


def compare_column(heave, reference):
    folder = ROOT / "calc" / "results" / TAG
    archive = ROOT / "hpc_results" / "open" / TAG
    settings = json.loads((folder / "configuration.json").read_text(encoding="utf-8"))
    original = json.loads((archive / "configuration.json").read_text(encoding="utf-8"))
    if settings != original:
        raise ValueError("Local and archived column configurations differ.")
    new_heave, actual = read_column(folder)
    delta = abs(new_heave - heave)
    print(f"Change in heave: {delta:.10f} mm")
    if delta >= 1e-4:
        raise ValueError("The heave difference must be below 0.0001 mm.")

    failures = []
    for key in FIELDS:
        a, b = actual[key], reference[key]
        bad = np.flatnonzero(~np.isclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=False))
        print(f"{key}: maximum absolute difference {np.max(np.abs(a - b)):.6g}")
        if bad.size:
            failures.append(f"{key} at zero-based indices {bad.tolist()}")
    return failures


def check_tables(heave):
    import pandas as pd
    from analysis import v7obs as obs

    path = ROOT / "calc/results/v640_watanabe_0p46_rigid/profile_48h.npz"
    with np.load(path, allow_pickle=False) as data:
        peak = float(data["reaction_Pa"].max()) / 1e6
    if round(peak) != 75:
        raise ValueError(f"Unexpected peak ice pressure: {peak:.6f} MPa")

    table = pd.read_csv(ROOT / "analysis/tdr_probe_rmse.csv")
    probes = table[(table.case == "watanabe_0p46") & (table.subset == "probes_above_10cm")]
    by_run = probes.set_index("run")
    if not by_run.index.is_unique:
        raise ValueError("Duplicate shallow-probe records for Watanabe at 48 h.")
    measured, _ = obs.watanabe("watanabe_0p46", "unfrozen")
    shallow = measured[obs.is_probe(measured.x_m) & (measured.x_m <= 0.10)]
    for tag, expected in (("v640_rigid", 0.136), ("v640_p1MPa", 0.004)):
        row = by_run.loc[tag]
        model = tag.removeprefix("v640_")
        folder = ROOT / "calc/results" / f"v640_watanabe_0p46_{model}"
        with np.load(folder / "profile_48h.npz", allow_pickle=False) as profile:
            liquid = profile["theta_l"] / profile["J"]
            score, count = obs.rmse(profile["depth_m"], liquid, shallow)
        np.testing.assert_allclose(score, row.rmse, rtol=1e-9, atol=1e-10, equal_nan=False)
        if row.n != 2 or count != 2 or round(score, 3) != expected:
            raise ValueError(f"{tag}: unexpected shallow-probe error")
        print(f"{tag}: two-probe RMSE {score:.6f}")

    text = subprocess.check_output(
        [sys.executable, "-X", "utf8", str(ROOT / "tables/make_table3.py")],
        encoding="utf-8",
    )
    if text.strip() != (ROOT / "tables/table3.md").read_text(encoding="utf-8").strip():
        raise ValueError("Table 3 differs from the archived text.")

    data = pd.read_csv(ROOT / "analysis/revision/water_balance_series.csv")
    series = data[data.tag == TAG].sort_values("time_h")
    if len(series) != 144 or not np.allclose(series.time_h, np.arange(0.5, 72.5, 0.5)):
        raise ValueError("Expected a half-hour record through 72 h.")
    if not abs(series.iloc[-1].heave - heave) < 1e-8:
        raise ValueError("The final heave differs from the water balance.")
    residual = (series.intake - series.S_unfrozen - series.S_frozen).to_numpy()
    if not np.max(np.abs(residual)) < 1e-9:
        raise ValueError("Water intake differs from the change in storage.")
    print(f"Peak ice pressure: {peak:.3f} MPa. Table 3 and 144 water balances agree.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerun", action="store_true", help="compare an existing local run")
    parser.add_argument("--core", action="store_true", help="check the open column only")
    args = parser.parse_args()
    heave, reference = read_column(ROOT / "hpc_results" / "open" / TAG)
    print(f"Archived heave at 72 h: {heave:.10f} mm")
    failures = compare_column(heave, reference) if args.rerun else []
    if not args.core:
        check_tables(heave)
    if failures:
        for message in failures:
            print(message, file=sys.stderr)
        sys.exit("Strict profile check failed. See NUMERICAL_CHECKS.md.")


if __name__ == "__main__":
    main()
