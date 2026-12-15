"""Table 3 of the accepted paper, assembled from archived error summaries."""
import pandas as pd
from pathlib import Path
A = Path(__file__).resolve().parents[1] / "analysis"
V = pd.read_csv(A / "validation_rmse.csv"); F = pd.read_csv(A / "fig12_values.csv")
NAME = {"total": "Total water content", "unfrozen": "Unfrozen water content", "ice": "Ice content (water equivalent)",
        "temperature": "Temperature (°C)", "water": "Water content w"}
SRC = {"mizoguchi": "a", "jame_test9": "b"}
ROWS = [("Mizoguchi", "mizoguchi", [12, 24, 50], ["total"]), ("Jame", "jame_test9", [12, 24, 72], ["temperature", "water"]),
        ("Watanabe, θ~0~ = 0.31", "watanabe_0p31", [48], ["total", "unfrozen"]), ("Watanabe, θ~0~ = 0.38", "watanabe_0p38", [48], ["total", "unfrozen"]),
        ("Watanabe, θ~0~ = 0.46", "watanabe_0p46", [48], ["total", "unfrozen"]), ("Zhou, θ~0~ = 0.325", "zhou_0p325", [24, 72], ["temperature", "total", "unfrozen", "ice"]),
        ("Zhou, θ~0~ = 0.16", "zhou_0p16", [24, 72], ["temperature", "total", "unfrozen", "ice"])]
def f(x, var):
    if pd.isna(x): return "–"
    return (f"{x:.3f}" if x < 0.1 else f"{x:.2f}") if var == "temperature" else f"{x:.3f}"
out = ["| Test | Time (h) | Quantity | Non-deformable | 1 MPa | Published |", "|---|---|---|---|---|---|"]
for name, case, times, vars_ in ROWS:
    first = True
    for t in times:
        for var in vars_:
            r = V[(V.case == case) & (V.time_h == t) & (V.variable == var)].iloc[0]
            same = abs(r.rmse_rigid - r.rmse_1MPa) < 5e-4
            sup = SRC.get(case, "c")
            out.append(f"| {name + ' ^' + sup + '^' if first else ''} | {t} | {NAME[var]} | {f(r.rmse_rigid, var)} | {f(r.rmse_1MPa, var)} | {f(r.rmse_published, var)} |")
            first = False
        if case == "watanabe_0p46":
            fz = F[F.case == "watanabe_0p46"]
            out.append(f"|  | 48 | Unfrozen water content, frozen zone | {f(float(fz[fz.p_MPa > 100].rmse_liquid_frozen.iloc[0]), 'u')} | "
                       f"{f(float(fz[(fz.p_MPa - 1).abs() < 1e-9].rmse_liquid_frozen.iloc[0]), 'u')} | – |")
            # 2026-10-14: TDR readings only (two probes above 10 cm); the other values were interpolated by Watanabe et al. (2013)
            P = pd.read_csv(A / "tdr_probe_rmse.csv"); P = P[(P.case == "watanabe_0p46") & (P.subset == "probes_above_10cm")]
            out.append(f"|  | 48 | Unfrozen water, TDR in frozen zone | {f(float(P[P.run == 'v640_rigid'].rmse.iloc[0]), 'u')} | "
                       f"{f(float(P[P.run == 'v640_p1MPa'].rmse.iloc[0]), 'u')} | – |")
print("\n".join(out))
