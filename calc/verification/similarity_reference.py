"""Similarity (Boltzmann) reference for the conduction-with-phase-change benchmark (cases/similarity_benchmark.json).

With no water flow, uniform total water theta0, fixed end temperatures and a semi-infinite domain, the energy equation
    de(T)/dt = d/dx (lambda(T) dT/dx)
has the exact similarity solution T(x, t) = T(eta), eta = x / sqrt(t), with
    d/deta (lambda T') + (eta / 2) de/deta = 0,  T(0) = Ts,  T(inf) = Ti.
Written with T as the independent variable on the frozen side (T < T_on, F = lambda dT/deta):
    deta/dT = lambda(T) / F,   dF/dT = -(eta / 2) c(T),   c = de/dT at fixed theta0,
and matched at the freezing onset T_on (theta0 = theta_eq(T_on)) to the exact erfc solution of the unfrozen side,
where e is linear in T and lambda is constant. The unknown surface flux F0 is found by shooting (brentq).

Constitutive functions are coded independently here and checked against the production state() (same case file),
c(T) is checked against a centred difference of the solver energy, the reference is checked against the global
energy balance  int (e - e_i) deta = -2 F0, and the shooting code is checked against the Neumann closed form in the
isothermal limit. Output: verification/similarity_reference.json and similarity_reference_profile.csv.
"""

import os
import sys
import json
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp, quad
from scipy.optimize import brentq
from scipy.special import erfc

R = Path(__file__).resolve().parents[1]
os.environ["SWR_CASE"] = "similarity_benchmark"
os.environ.pop("SWR_OVERRIDE", None)
sys.path.insert(0, str(R / "solver"))
import multicase_energy_centered as b

P = b.P
th0, Ts, Ti = P["initial_theta"], P["coolant_T_C"], P["initial_T_C"]
N0, NG, RES, al, nv, m = b.N0, b.NG, b.RES, P["alpha"], P["n_vg"], P["m_vg"]
rw, ri, cw, ci, L, Tm, g, dc = b.rw, b.ri, b.cw, b.ci, b.L, b.Tm, b.g, b.dc
lnk = dict(
    s=np.log(P["k_grain"]), w=np.log(P["k_water"]), i=np.log(P["k_ice"]), a=np.log(P["k_air"])
)


def hc(tc):
    T = Tm + tc
    return (dc * (tc - T * np.log1p(tc / Tm)) + L * tc / Tm) / g


def ret(h):
    return RES + (N0 - RES) * (1 + (al * np.maximum(-h, 0)) ** nv) ** (-m)


def dret(h):  # d theta / d h on h < 0
    x = al * (-h)
    return (N0 - RES) * m * nv * al**nv * (-h) ** (nv - 1) * (1 + x**nv) ** (-m - 1)


def liq(tc):
    return np.minimum(th0, ret(hc(tc))) if tc < 0 else th0


def lam(tc):
    u = liq(tc)
    ice = rw * (th0 - u) / ri
    gas = max(NG - u - ice, 0.0)
    return float(np.exp((1 - NG) * lnk["s"] + u * lnk["w"] + ice * lnk["i"] + gas * lnk["a"]))


def cap(tc):
    u = liq(tc)
    return b.Cs + cw * rw * u + ci * rw * (th0 - u)


def c_app(tc):  # de/dT at fixed theta0 (exact; frozen branch adds (rw T / g) B^2 dtheta/dh)
    if tc >= T_on:
        return cap(tc)
    T = Tm + tc
    B = L / Tm - dc * np.log(T / Tm)
    return cap(tc) + rw * T / g * B * B * dret(hc(tc))


def e_solver(tc):
    y = np.array([[th0, tc / b.TS]])
    return float(b.state(y)["e"][0])


T_on = brentq(lambda t: ret(hc(t)) - th0, -5.0, -1e-9, xtol=1e-15, rtol=1e-15)
lam2, C2 = lam(Ti), cap(Ti)
k2 = lam2 / C2

# ---- consistency with the production constitutive functions
chk_T = [Ts, -3.0, -1.0, -0.3, -0.1, 0.5 * T_on, 1.0, Ti]
st = b.state(np.column_stack([np.full(len(chk_T), th0), np.array(chk_T) / b.TS]))
dev_lam = float(np.max(np.abs(st["conductivity"] - np.array([lam(t) for t in chk_T]))))
dev_liq = float(np.max(np.abs(st["theta_l"] - np.array([liq(t) for t in chk_T]))))
c_fd = []
for t in [Ts, -3.0, -1.0, -0.3, -0.1, 2 * T_on, 1.0]:
    d = 1e-5
    c_fd.append(abs((e_solver(t + d) - e_solver(t - d)) / (2 * d) / c_app(t) - 1))
dev_c = float(max(c_fd))


def shoot(F0, segs, cfun, lfun, dense=False):
    def rhs(t, y):
        eta, F, J, Ei = y
        lt = lfun(t)
        if not dense:
            return [lt / F, -0.5 * eta * cfun(t), 0.0, 0.0]
        return [lt / F, -0.5 * eta * cfun(t), z_of(t) * lt / F, (e_of(t) - e_i) * lt / F]

    def hit(t, y):
        return y[1] - 1e-12 * F0

    hit.terminal = True
    y0 = [0.0, F0, 0.0, 0.0]
    sols = []
    for a, bb in segs:
        s = solve_ivp(
            rhs,
            (a, bb),
            y0,
            method="DOP853",
            rtol=1e-12,
            atol=1e-15,
            events=hit,
            dense_output=dense,
        )
        sols.append(s)
        if s.status == 1:
            return None, sols
        y0 = s.y[:, -1]
    return y0, sols


# ---- (1) check of the shooting code against the Neumann closed form (isothermal limit, synthetic properties)
NE = json.loads((R / "verification" / "neumann_reference.json").read_text())
dT = 1e-4


def ne_c(t):
    return NE["C1"] + (NE["Lv"] / dT if t > -dT else 0.0)


def ne_l(t):
    return NE["k1"]


z_of = lambda t: 0.0
e_i = 0.0
e_of = lambda t: 0.0


def ne_mis(F0):
    y, _ = shoot(F0, [(-10.0, -dT), (-dT, 0.0)], ne_c, ne_l)
    if y is None:
        return -1e30
    eta, F = y[0], y[1]
    kk = NE["k2"] / NE["C2"]
    return F - NE["k2"] * (2.0 - 0.0) * np.exp(-(eta**2) / (4 * kk)) / (
        np.sqrt(np.pi * kk) * erfc(eta / (2 * np.sqrt(kk)))
    )


Fs = np.geomspace(1.0, 1e7, 50)
ms = [ne_mis(f) for f in Fs]
ib = next(i for i in range(len(ms) - 1) if ms[i] < 0 < ms[i + 1])
F0n = brentq(ne_mis, Fs[ib], Fs[ib + 1], xtol=1e-14, rtol=1e-14)
eta_ne = shoot(F0n, [(-10.0, -dT), (-dT, 0.0)], ne_c, ne_l)[0][0]
neumann_rel = abs(eta_ne / NE["front_coeff_m_per_sqrt_s"] - 1)

# ---- (2) similarity solution for the benchmark soil
e_i = e_solver(Ti)
z_of = lambda t: rw * (th0 - liq(t))
e_of = e_solver


def mis(F0):
    y, _ = shoot(F0, [(Ts, T_on)], c_app, lam)
    if y is None:
        return -1e30
    eta, F = y[0], y[1]
    return F - lam2 * (Ti - T_on) * np.exp(-(eta**2) / (4 * k2)) / (
        np.sqrt(np.pi * k2) * erfc(eta / (2 * np.sqrt(k2)))
    )


Fs = np.geomspace(1.0, 1e7, 50)
ms = [mis(f) for f in Fs]
ib = next(i for i in range(len(ms) - 1) if ms[i] < 0 < ms[i + 1])
F0 = brentq(mis, Fs[ib], Fs[ib + 1], xtol=1e-14, rtol=1e-14)
yend, sols = shoot(F0, [(Ts, T_on)], c_app, lam, dense=True)
eta_on, F_on, Jice, Efro = yend
# unfrozen side: T = Ti - (Ti - T_on) erfc(eta / 2 sqrt k2) / erfc(eta_on / 2 sqrt k2)
s_on = eta_on / (2 * np.sqrt(k2))
Ec = erfc(s_on)


def T_unf(eta):
    return Ti - (Ti - T_on) * erfc(eta / (2 * np.sqrt(k2))) / Ec


E_unf = quad(
    lambda q: C2 * (T_unf(q) - Ti), eta_on, eta_on + 60 * np.sqrt(k2), limit=400, epsabs=1e-12
)[0]
energy_balance_rel = abs((Efro + E_unf) / (-2 * F0) - 1)

# dense table T(eta) on the frozen side
Tg = np.unique(np.r_[np.linspace(Ts, T_on, 4001), T_on - np.geomspace(1e-9, 0.2, 2000)])
Tg = Tg[(Tg >= Ts) & (Tg <= T_on)]
eta_g = sols[0].sol(Tg)[0]


def T_ref(eta):
    eta = np.asarray(eta, float)
    out = np.empty_like(eta)
    fz = eta <= eta_on
    out[fz] = np.interp(eta[fz], eta_g, Tg)
    out[~fz] = T_unf(eta[~fz])
    return out


etas = np.r_[np.linspace(0, eta_on, 801), eta_on + np.linspace(0, 12 * np.sqrt(k2), 801)[1:]]
Tp = T_ref(etas)
zp = np.array([z_of(t) for t in Tp])
np.savetxt(
    R / "verification" / "similarity_reference_profile.csv",
    np.column_stack([etas, Tp, zp]),
    delimiter=",",
    header="eta_m_per_sqrt_s,T_C,ice_mass_kg_m3",
    comments="",
)
out = dict(
    theta0=th0,
    Ts=Ts,
    Ti=Ti,
    T_onset_C=T_on,
    lambda_unfrozen=lam2,
    C_unfrozen=C2,
    F0_W_m2_sqrt_s=F0,
    eta_onset=eta_on,
    X_onset_24h_m=eta_on * np.sqrt(24 * 3600),
    X_onset_96h_m=eta_on * np.sqrt(96 * 3600),
    ice_integral_kg_m2_per_sqrt_s=Jice,
    ice_mass_24h_kg_m2=Jice * np.sqrt(24 * 3600),
    ice_mass_96h_kg_m2=Jice * np.sqrt(96 * 3600),
    check_lambda_vs_solver=dev_lam,
    check_liquid_vs_solver=dev_liq,
    check_capacity_rel_vs_solver_energy=dev_c,
    check_energy_balance_rel=energy_balance_rel,
    check_neumann_limit_rel=neumann_rel,
    neumann_limit_dT=dT,
)
(R / "verification" / "similarity_reference.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
