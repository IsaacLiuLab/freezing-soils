"""Evaluate the Jacobian on the active branch of the rigid pore constraint."""

import numpy as np
import json
import argparse
import multicase_energy_centered as b


def differential(theta, tc):
    l, z, ice, gas, h, p, K, act, eq = b.phase(theta, tc)
    rawse = (l - b.RES) / (b.N0 - b.RES)
    se = np.minimum(rawse, 1 - 1e-12)
    m = b.P["m_vg"]
    nv = b.P["n_vg"]
    al = b.P["alpha"]
    hp = np.where(
        rawse >= 1,
        0.0,
        (se ** (-1 / m) - 1) ** (1 / nv - 1) * se ** (-1 / m - 1) / (al * nv * m * (b.N0 - b.RES)),
    )
    B = b.L / b.Tm - b.dc * np.log1p(tc / b.Tm)
    frozen = z > 1e-12
    ld = np.where(act, b.rw / (b.rw - b.ri), np.where(frozen, 0.0, 1.0))
    lt = np.divide(B, b.g * hp, out=np.zeros_like(B), where=frozen & ~act)
    dl = np.stack([ld, lt], axis=-1)
    dz = b.rw * (np.array([1.0, 0.0]) - dl)
    dh = hp[..., None] * dl
    dp = np.where(
        act[..., None],
        (b.g * dh - np.stack([np.zeros_like(B), B], axis=-1)) / (1 / b.ri - 1 / b.rw),
        0.0,
    )
    dheff = dh + dp / (b.rw * b.g)
    dhl = b.g * dheff + np.array([0.0, b.cw])
    C = b.Cs + b.cw * b.rw * l + b.ci * z
    de = (
        (b.rw * (b.cw * tc + b.g * h))[..., None] * dl
        + (b.ci * tc - b.L)[..., None] * dz
        + np.stack([np.zeros_like(C), C], axis=-1)
    )
    F = 1 - (1 - se ** (1 / m)) ** m
    a_log = np.where(
        rawse >= 1,
        0.0,
        (b.P["pore_connectivity"] / se + 2 * (1 - se ** (1 / m)) ** (m - 1) * se ** (1 / m - 1) / F)
        / (b.N0 - b.RES),
    )
    beta = b.P["omega"] * np.log(10) * b.rw / (b.ri * (b.NI - b.RES))
    if b.P["impedance_basis"] == "total_water":
        dlogI = (
            -b.P["omega"]
            * np.log(10)
            * (
                (b.rw / b.ri) * (np.array([1.0, 0.0]) - dl) / theta[..., None]
                - ice[..., None] * np.array([1.0, 0.0]) / theta[..., None] ** 2
            )
        )
        dK = K[..., None] * (a_log[..., None] * dl + dlogI)
    else:
        dK = K[..., None] * ((a_log + beta)[..., None] * dl - beta * np.array([1.0, 0.0]))
    thermal_gas = np.maximum(gas, 0.0) if b.THERM_EXT == "clip_gas" else gas
    dg = -dl - dz / b.ri
    if b.THERM_EXT == "clip_gas":
        dg = np.where((gas > 0.0)[..., None], dg, 0.0)
    lam = np.exp(
        (1 - b.NG) * np.log(b.P["k_grain"])
        + l * np.log(b.P["k_water"])
        + ice * np.log(b.P["k_ice"])
        + thermal_gas * np.log(b.P["k_air"])
    )
    dlam = lam[..., None] * (
        np.log(b.P["k_water"]) * dl + np.log(b.P["k_ice"]) * dz / b.ri + np.log(b.P["k_air"]) * dg
    )
    if b.P["thermal_mixture"] == "arithmetic":
        dlam = b.P["k_water"] * dl + b.P["k_ice"] * dz / b.ri + b.P["k_air"] * dg
    return dict(dl=dl, dh=dheff, dhl=dhl, de=de, dK=dK, dlam=dlam, K=K)


def jacobian(y, old, dt, dx, r):
    s = b.state(y)
    n = len(y)
    d = differential(y[:, 0], s["T_C"])
    D = b.P["gravity_component"] - np.diff(s["h"]) / dx
    tl = s["theta"][:-1]
    tr = s["theta"][1:]
    tc = 0.5 * (s["T_C"][:-1] + s["T_C"][1:])
    gt = tc - (b.Tm + tc) * np.log1p(tc / b.Tm)
    hc = (b.dc * gt + b.L * tc / b.Tm) / b.g
    eq = np.where(tc < 0, b.retention(hc), b.N0)
    crit = (b.ri * b.NC + (b.rw - b.ri) * eq) / b.rw if b.CAP_ON else eq
    lo = np.minimum(tl, tr)
    hi = np.maximum(tl, tr)
    candidates = np.stack([tl, tr, np.clip(eq, lo, hi), np.clip(crit, lo, hi)])
    dd = differential(candidates, np.broadcast_to(tc, candidates.shape))
    ks = dd["K"]
    take_min = (tl <= tr) == (D >= 0)
    choice = np.where(take_min, np.argmin(ks, axis=0), np.argmax(ks, axis=0))
    idx = np.arange(n - 1)
    M = ks[choice, idx]
    kd = dd["dK"][choice, idx, :]
    # Interior threshold derivatives; at clipped endpoints the first endpoint wins ties.
    eqh = (eq - b.RES) / (b.N0 - b.RES)
    eqh = np.minimum(eqh, 1 - 1e-14)
    hp = (
        (eqh ** (-1 / b.P["m_vg"]) - 1) ** (1 / b.P["n_vg"] - 1)
        * eqh ** (-1 / b.P["m_vg"] - 1)
        / (b.P["alpha"] * b.P["n_vg"] * b.P["m_vg"] * (b.N0 - b.RES))
    )
    eqt = np.where(tc < 0, (b.L / b.Tm - b.dc * np.log1p(tc / b.Tm)) / (b.g * hp), 0.0)
    candt = np.where(choice == 2, eqt, np.where(choice == 3, (b.rw - b.ri) / b.rw * eqt, 0.0))
    mt = kd[:, 1] + kd[:, 0] * candt
    ml = np.column_stack([np.where(choice == 0, kd[:, 0], 0.0), 0.5 * mt])
    mr = np.column_stack([np.where(choice == 1, kd[:, 0], 0.0), 0.5 * mt])
    ql = D[:, None] * ml + M[:, None] * d["dh"][:-1] / dx
    qr = D[:, None] * mr - M[:, None] * d["dh"][1:] / dx
    q = M * D
    kl = s["conductivity"][:-1]
    kr = s["conductivity"][1:]
    kh = b.harmonic(kl, kr)
    diff = np.diff(s["T_C"])
    heatl = -((2 * kr * kr / (kl + kr) ** 2)[:, None] * d["dlam"][:-1]) * diff[
        :, None
    ] / dx + np.column_stack([np.zeros(n - 1), kh / dx])
    heatr = -((2 * kl * kl / (kl + kr) ** 2)[:, None] * d["dlam"][1:]) * diff[
        :, None
    ] / dx - np.column_stack([np.zeros(n - 1), kh / dx])
    up = q >= 0
    hu = np.where(up, s["hl"][:-1], s["hl"][1:])
    el = heatl + b.rw * (ql * hu[:, None] + q[:, None] * np.where(up[:, None], d["dhl"][:-1], 0.0))
    er = heatr + b.rw * (qr * hu[:, None] + q[:, None] * np.where(~up[:, None], d["dhl"][1:], 0.0))
    diag = np.zeros((n, 2, 2))
    low = np.zeros((n - 1, 2, 2))
    upper = np.zeros((n - 1, 2, 2))
    diag[:, 0, 0] = 1.0
    diag[:, 1, :] = d["de"] / b.ES
    diag[:-1, 0, :] += dt / dx * ql
    diag[1:, 0, :] -= dt / dx * qr
    upper[:, 0, :] = dt / dx * qr
    low[:, 0, :] = -dt / dx * ql
    grav = b.P["gravity_component"] * 0.5 * b.g * b.rw * dt
    diag[:-1, 1, :] += (dt / dx * el - grav * ql) / b.ES
    diag[1:, 1, :] += (-dt / dx * er - grav * qr) / b.ES
    upper[:, 1, :] = (dt / dx * er - grav * qr) / b.ES
    low[:, 1, :] = (-dt / dx * el - grav * ql) / b.ES
    lam = s["conductivity"][0]
    G = 1 / ((0.0 if b.P["top_type"] == "dirichlet" else 1 / b.P["h_top"]) + dx / (2 * lam))
    top = G * G * dx / (2 * lam * lam) * d["dlam"][0] * (
        b.P["coolant_T_C"] - s["T_C"][0]
    ) - np.array([0.0, G])
    diag[0, 1, :] -= dt / dx * top / b.ES
    if b.P["bottom_type"] == "dirichlet":
        bot = (
            2
            / dx
            * (
                d["dlam"][-1] * (s["T_C"][-1] - b.P["bottom_T_C"])
                + np.array([0.0, s["conductivity"][-1]])
            )
        )
        diag[-1, 1, :] += dt / dx * bot / b.ES
    # Second unknown is temperature / TS.
    diag[:, :, 1] *= b.TS
    low[:, :, 1] *= b.TS
    upper[:, :, 1] *= b.TS
    J = np.zeros((7, 2 * n))
    for rr in range(2):
        for cc in range(2):
            ids = np.arange(n)
            J[3 + rr - cc, 2 * ids + cc] = diag[:, rr, cc]
            ids = np.arange(n - 1)
            J[3 + rr - cc - 2, 2 * (ids + 1) + cc] = upper[:, rr, cc]
            J[3 + rr - cc + 2, 2 * ids + cc] = low[:, rr, cc]
    return J


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--cells", type=int, default=40)
    pa.add_argument("--dt", type=float, default=75)
    pa.add_argument("--hours", type=float, default=1)
    pa.add_argument("--tag", default="analytic_smoke")
    a = pa.parse_args()
    b.jacobian = jacobian
    try:
        b.run(a.cells, a.dt, a.hours, a.tag)
    finally:
        path = b.R / "results" / a.tag / "configuration.json"
        if path.exists():
            cfg = json.loads(path.read_text())
            cfg["jacobian"] = "analytical active-branch derivatives, same residual equations"
            path.write_text(json.dumps(cfg, indent=2))
