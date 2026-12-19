"""Neumann two-phase similarity solution with the solver's own zone properties (frozen: liquid = theta_r, ice from mass;
unfrozen: initial water). Front X(t) = 2 xi sqrt(kappa1 t). Writes verification/neumann_reference.json.
"""

import json
import numpy as np
from scipy.special import erf, erfc
from scipy.optimize import brentq
from pathlib import Path

R = Path(__file__).resolve().parents[1]
P = json.loads((R / "cases" / "neumann_benchmark.json").read_text())["parameters"]
n, th0, thr, rw, ri = P["porosity"], P["initial_theta"], P["theta_r"], P["rho_w"], P["rho_i"]
Cs = P["grain_capacity"] * (1 - n)
ice = rw * (th0 - thr) / ri  # ice volume when frozen (liquid = theta_r)
lam = lambda fs, fl, fi, fg: float(
    np.exp(
        fs * np.log(P["k_grain"])
        + fl * np.log(P["k_water"])
        + fi * np.log(P["k_ice"])
        + fg * np.log(P["k_air"])
    )
)
k1 = lam(1 - n, thr, ice, n - thr - ice)
k2 = lam(1 - n, th0, 0.0, n - th0)
C1 = Cs + P["cw"] * rw * thr + P["ci"] * rw * (th0 - thr)
C2 = Cs + P["cw"] * rw * th0
Lv = rw * P["L"] * (th0 - thr)
Ts, Ti, Tf = P["coolant_T_C"], P["initial_T_C"], 0.0
a1, a2 = k1 / C1, k2 / C2


def f(xi):
    lhs = k1 * (Tf - Ts) * np.exp(-(xi**2)) / (erf(xi) * np.sqrt(np.pi * a1)) - k2 * (
        Ti - Tf
    ) * np.exp(-(xi**2) * a1 / a2) / (erfc(xi * np.sqrt(a1 / a2)) * np.sqrt(np.pi * a2))
    return lhs - Lv * xi * np.sqrt(a1)


xi = brentq(f, 1e-6, 3.0)
out = dict(
    k1=k1,
    k2=k2,
    C1=C1,
    C2=C2,
    Lv=Lv,
    kappa1=a1,
    kappa2=a2,
    xi=xi,
    front_coeff_m_per_sqrt_s=2 * xi * np.sqrt(a1),
    X_24h=2 * xi * np.sqrt(a1 * 24 * 3600),
    X_96h=2 * xi * np.sqrt(a1 * 96 * 3600),
    stefan_number=C1 * (Tf - Ts) / Lv,
)
json.dump(out, open(R / "verification" / "neumann_reference.json", "w"), indent=2)
print(json.dumps(out, indent=2))
