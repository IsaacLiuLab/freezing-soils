"""Table 3 of the accepted paper, assembled from archived error summaries."""

from pathlib import Path

import pandas as pd

ANALYSIS = Path(__file__).resolve().parents[1] / "analysis"
NAME = {
    "total": "Total water content",
    "unfrozen": "Unfrozen water content",
    "ice": "Ice content (water equivalent)",
    "temperature": "Temperature (°C)",
    "water": "Water content w",
}
SRC = {"mizoguchi": "a", "jame_test9": "b"}
ROWS = [
    ("Mizoguchi", "mizoguchi", [12, 24, 50], ["total"]),
    ("Jame", "jame_test9", [12, 24, 72], ["temperature", "water"]),
    ("Watanabe, θ~0~ = 0.31", "watanabe_0p31", [48], ["total", "unfrozen"]),
    ("Watanabe, θ~0~ = 0.38", "watanabe_0p38", [48], ["total", "unfrozen"]),
    ("Watanabe, θ~0~ = 0.46", "watanabe_0p46", [48], ["total", "unfrozen"]),
    ("Zhou, θ~0~ = 0.325", "zhou_0p325", [24, 72], ["temperature", "total", "unfrozen", "ice"]),
    ("Zhou, θ~0~ = 0.16", "zhou_0p16", [24, 72], ["temperature", "total", "unfrozen", "ice"]),
]


def format_error(value, variable=None):
    if pd.isna(value):
        return "–"
    if variable == "temperature" and value >= 0.1:
        return f"{value:.2f}"
    return f"{value:.3f}"


def frozen_rows():
    """Report all frozen-zone points and the two direct TDR readings separately."""
    zone = pd.read_csv(ANALYSIS / "fig12_values.csv")
    zone = zone[zone.case == "watanabe_0p46"]
    rigid = zone.loc[zone.p_MPa > 100, "rmse_liquid_frozen"].item()
    limited = zone.loc[(zone.p_MPa - 1).abs() < 1e-9, "rmse_liquid_frozen"].item()
    yield ("Unfrozen water content, frozen zone", rigid, limited)

    tdr = pd.read_csv(ANALYSIS / "tdr_probe_rmse.csv")
    shallow = tdr[(tdr.case == "watanabe_0p46") & (tdr.subset == "probes_above_10cm")]
    by_run = shallow.set_index("run").rmse
    yield ("Unfrozen water, TDR in frozen zone", by_run["v640_rigid"], by_run["v640_p1MPa"])


def table_rows():
    scores = pd.read_csv(ANALYSIS / "validation_rmse.csv")
    index = scores.set_index(["case", "time_h", "variable"])
    if not index.index.is_unique:
        raise ValueError("Duplicate records in validation_rmse.csv")

    yield "| Test | Time (h) | Quantity | Non-deformable | 1 MPa | Published |"
    yield "|---|---|---|---|---|---|"
    for name, case, times, variables in ROWS:
        label = f"{name} ^{SRC.get(case, 'c')}^"
        for hour in times:
            for variable in variables:
                row = index.loc[(case, hour, variable)]
                values = (row.rmse_rigid, row.rmse_1MPa, row.rmse_published)
                cells = " | ".join(format_error(v, variable) for v in values)
                yield f"| {label} | {hour} | {NAME[variable]} | {cells} |"
                label = ""
            if case == "watanabe_0p46":
                for quantity, rigid, limited in frozen_rows():
                    values = f"{format_error(rigid)} | {format_error(limited)}"
                    yield f"|  | {hour} | {quantity} | {values} | – |"


if __name__ == "__main__":
    print("\n".join(table_rows()))
