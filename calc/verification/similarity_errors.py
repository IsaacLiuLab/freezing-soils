"""Compare temperature, ice mass and front position with the similarity solution.
Per mesh and time: max and RMS temperature error over the cells, relative error of the ice inventory int rho_w(theta0 - theta_l) dx,
and error of the freezing-onset isotherm position (linear interpolation of cell-centre temperatures).
Output: verification/similarity_errors.csv"""

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "verification"))
from run_similarity import MESH

missing = []
for n in MESH:
    path = R / "results" / f"similarity_n{n}" / "status.json"
    if not path.is_file() or not json.loads(path.read_text()).get("complete"):
        missing.append(str(n))
if missing:
    sys.exit(
        "Missing or incomplete meshes: "
        + ", ".join(missing)
        + ". Run calc/verification/run_similarity.py first."
    )

import similarity_reference as ref

rows = []
for n in MESH:
    d = R / "results" / f"similarity_n{n}"
    st = json.loads((d / "status.json").read_text())
    for h in (6, 12, 24, 48, 96):
        s = np.load(d / f"profile_{h:g}h.npz")
        x = s["depth_m"]
        t = h * 3600.0
        dx = x[1] - x[0]
        Tr = ref.T_ref(x / np.sqrt(t))
        err = s["T_C"] - Tr
        ice = float(np.sum(s["ice_mass"]) * dx)
        ice_ref = ref.Jice * np.sqrt(t)
        T = s["T_C"]
        k = int(np.argmax(T > ref.T_on))
        xf = (
            x[k - 1] + (ref.T_on - T[k - 1]) * (x[k] - x[k - 1]) / (T[k] - T[k - 1])
            if k > 0
            else np.nan
        )
        rows.append(
            dict(
                cells=n,
                dx_m=dx,
                dt_max_s=json.loads((d / "configuration.json").read_text())["dtmax"],
                time_h=h,
                max_abs_T_err_K=float(np.max(np.abs(err))),
                rms_T_err_K=float(np.sqrt(np.mean(err[x < 0.6] ** 2))),
                ice_rel_err=ice / ice_ref - 1.0,
                front_m=xf,
                front_ref_m=ref.eta_on * np.sqrt(t),
                front_err_m=xf - ref.eta_on * np.sqrt(t),
                energy_err_rel=st["max_abs_energy_error_J_m2"] / abs(st["energy_supply_J_m2"]),
                rejected_steps=st["rejected_steps"],
                steps=st["steps"],
            )
        )
E = pd.DataFrame(rows)
E.to_csv(R / "verification" / "similarity_errors.csv", index=False)
pd.set_option("display.width", 220)
print(E[E.time_h.isin([24, 96])].to_string(index=False, float_format=lambda v: f"{v:.3e}"))
for h in (24, 96):
    e = E[E.time_h == h].sort_values("dx_m")
    for c in ("max_abs_T_err_K", "rms_T_err_K", "ice_rel_err", "front_err_m"):
        y = np.abs(e[c].values)
        xx = e.dx_m.values
        if len(y) >= 2:
            print(
                h, "h", c, "observed orders:", np.round(np.diff(np.log(y)) / np.diff(np.log(xx)), 2)
            )

# Space-time measures over all dense snapshots in 6-96 h (averages out the front position relative to the grid)
rows2 = []
for n in (25, 50, 100, 200, 400, 800):
    d = R / "results" / f"similarity_n{n}"
    eT2, eF, eI = [], [], []
    for h in np.arange(6.0, 96.01, 0.5):
        s = np.load(d / f"profile_{h:g}h.npz")
        x = s["depth_m"]
        t = h * 3600.0
        dx = x[1] - x[0]
        err = s["T_C"] - ref.T_ref(x / np.sqrt(t))
        eT2.append(np.mean(err[x < 0.6] ** 2))
        T = s["T_C"]
        k = int(np.argmax(T > ref.T_on))
        xf = x[k - 1] + (ref.T_on - T[k - 1]) * (x[k] - x[k - 1]) / (T[k] - T[k - 1])
        eF.append(abs(xf - ref.eta_on * np.sqrt(t)))
        eI.append(abs(np.sum(s["ice_mass"]) * dx / (ref.Jice * np.sqrt(t)) - 1))
    rows2.append(
        dict(
            cells=n,
            dx_m=1.0 / n,
            T_rms_spacetime_K=float(np.sqrt(np.mean(eT2))),
            front_mean_abs_err_m=float(np.mean(eF)),
            front_max_abs_err_m=float(np.max(eF)),
            ice_mean_abs_rel_err=float(np.mean(eI)),
        )
    )
S = pd.DataFrame(rows2)
S.to_csv(R / "verification" / "similarity_errors_spacetime.csv", index=False)
print(S.to_string(index=False, float_format=lambda v: f"{v:.3e}"))
for c in ("T_rms_spacetime_K", "front_mean_abs_err_m", "ice_mean_abs_rel_err"):
    print(
        c,
        "observed orders:",
        np.round(np.diff(np.log(S[c].values)) / np.diff(np.log(S.dx_m.values)), 2),
    )
