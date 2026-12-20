"""Test how pore opening affects the retention curve.

In an expanded cell, scale theta_s by the pore volume ratio a/n0.
At h = h_c + p_max dv / g, define kap = theta_s / n0. The water balance
and retention curve then give

    theta_u = [theta_r (1 - S_e) + kap S_e (rho_w/rho_i) theta]
              / [1 + kap S_e (rho_w/rho_i - 1)].

This sensitivity test leaves the capillary energy unchanged."""

from pathlib import Path
import json
import argparse
import time
import traceback
import os
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.integrate import cumulative_simpson
from scipy.linalg import solve_banded

R = Path(__file__).resolve().parents[1]
CASE = os.environ["SWR_CASE"]
CFG = json.loads((R / "cases" / f"{CASE}.json").read_text(encoding="utf-8"))
P = CFG["parameters"]
OVERRIDE = os.environ.get("SWR_OVERRIDE")
P.update(json.loads(OVERRIDE) if OVERRIDE else {})
N0 = P.get("theta_s", P["porosity"])  # SWCC saturation, distinct from geometric porosity NG
NG = P.get("n_geom", P["porosity"])
NC = P.get("n_cap", P["porosity"])
CAP_ON = NC is not None
NI = P.get("impedance_porosity", NG)
THERM_EXT = P.get("thermal_extension", "clip_gas")
PMAX = P.get("p_max", None)
RES = P["theta_r"]
rw = P["rho_w"]
ri = P["rho_i"]
g = P["g"]
L = P["L"]
Tm = P["Tm"]
cw = P["cw"]
ci = P["ci"]
dc = ci - cw
Cs = P["grain_capacity"] * (1 - NG)
ES = P["energy_scale"]
TS = P["time_temperature_scale"]
dv = 1 / ri - 1 / rw


def retention(h):
    return RES + (N0 - RES) * (1 + (P["alpha"] * np.maximum(-h, 0)) ** P["n_vg"]) ** (-P["m_vg"])


def pressure(theta):
    se = (np.asarray(theta) - RES) / (N0 - RES)
    return -np.maximum(se ** (-1 / P["m_vg"]) - 1, 0) ** (1 / P["n_vg"]) / P["alpha"]


# Reference-centered capillary energy avoids extrapolation and subtractive cancellation.
tgrid = np.unique(np.r_[RES + np.geomspace(1e-9, N0 - RES, 120001), P["initial_theta"]])
iref = int(np.searchsorted(tgrid, P["initial_theta"]))
fgrid = rw * g * pressure(tgrid)
vgrid = np.empty_like(tgrid)
vgrid[iref:] = cumulative_simpson(fgrid[iref:], x=tgrid[iref:], initial=0.0)
vgrid[: iref + 1] = (-cumulative_simpson(fgrid[iref::-1], x=-tgrid[iref::-1], initial=0.0))[::-1]
vcap = PchipInterpolator(tgrid, vgrid, extrapolate=False)
vref = 0.0


def phase(theta, tc):
    temp = Tm + tc
    gt = tc - temp * np.log1p(tc / Tm)
    hc = (dc * gt + L * tc / Tm) / g
    eq = retention(hc)
    base = np.where(tc < 0, np.minimum(theta, eq), theta)
    capliq = (rw * theta - ri * NC) / (rw - ri) if CAP_ON else np.full_like(theta, -np.inf)
    active = capliq > base
    liq = np.maximum(base, capliq)
    h = pressure(liq)
    A = -dc * gt - L * tc / Tm + g * h
    reaction = np.where(active, A / dv, 0.0)
    expanded = np.zeros(np.shape(active), dtype=bool)
    if PMAX is not None:
        over = active & (reaction > PMAX)
        if np.any(over):
            hx = hc + PMAX * dv / g
            se = (retention(hx) - RES) / (N0 - RES)
            rr = rw / ri
            kap = N0 / NG
            up = np.minimum(
                theta, (RES * (1 - se) + kap * se * rr * theta) / (1 + kap * se * (rr - 1))
            )  # theta_s scaled by a/n0 (current pore volume)
            liq = np.where(over, up, liq)
            h = np.where(over, hx, pressure(np.minimum(liq, N0 - 1e-12)))
            reaction = np.where(over, PMAX, reaction)
            active = active & ~over
            expanded = over
    z = rw * (theta - liq)
    ice = z / ri
    apore = np.where(expanded, liq + ice, NG)
    gas = apore - liq - ice
    se = np.minimum((liq - RES) / (N0 - RES), 1.0)
    kr = se ** P["pore_connectivity"] * (1 - (1 - se ** (1 / P["m_vg"])) ** P["m_vg"]) ** 2
    denom = theta if P["impedance_basis"] == "total_water" else NI - RES
    K = P["Ksat"] * kr * 10 ** (-P["omega"] * ice / denom)
    if P.get("conductivity_model") == "power_temperature":
        # In saturated soil the temperature factor gives Eq. 22 of Ming and Li
        # (2015). The Mualem factor accounts for the air-filled pore space.
        st = np.minimum((theta - RES) / (N0 - RES), 1.0)
        krt = st ** P["pore_connectivity"] * (1 - (1 - st ** (1 / P["m_vg"])) ** P["m_vg"]) ** 2
        K = P["Ksat"] * krt * (1 - np.minimum(tc, 0.0)) ** P["beta_k"]
    return liq, z, ice, gas, h, reaction, K, active, eq, apore, expanded


def state(y):
    theta = y[:, 0]
    tc = y[:, 1] * TS
    temp = Tm + tc
    liq, zmass, ice, gas, h, reaction, K, active, eq, apore, expanded = phase(theta, tc)
    J = 1.0 + (apore - NG)
    cap = Cs + cw * rw * liq + ci * zmass
    energy = cap * tc - L * zmass + vcap(liq) - vref
    heff = h + reaction / (rw * g)
    hl = cw * tc + g * heff
    thermal_gas = np.maximum(gas, 0.0) if THERM_EXT == "clip_gas" else gas
    fs, fl, fi, fg = (1 - NG) / J, liq / J, ice / J, thermal_gas / J
    conductivity = (
        (fs * P["k_grain"] + fl * P["k_water"] + fi * P["k_ice"] + fg * P["k_air"])
        if P["thermal_mixture"] == "arithmetic"
        else np.exp(
            fs * np.log(P["k_grain"])
            + fl * np.log(P["k_water"])
            + fi * np.log(P["k_ice"])
            + fg * np.log(P["k_air"])
        )
    )
    B = L / Tm - dc * np.log(temp / Tm)
    hc = (dc * (tc - temp * np.log1p(tc / Tm)) + L * tc / Tm) / g
    eps = 1e-5
    theta_h = (retention(hc + eps) - retention(hc - eps)) / (2 * eps)
    ceq = np.where((zmass > 1e-9) & ~active, cap + (rw * temp / g) * B * B * theta_h, cap)
    return dict(
        theta=theta,
        T_C=tc,
        theta_l=liq,
        ice_mass=zmass,
        theta_i=ice,
        gas=gas,
        h=heff,
        capillary_h=h,
        reaction_Pa=reaction,
        capacity_active=active,
        volume_excess=np.where(expanded, apore - NG, np.maximum(-gas, 0.0)),
        J=J,
        expanded=expanded,
        e=energy,
        hl=hl,
        K=K,
        conductivity=conductivity,
        c_eq=ceq,
    )


def godunov_mobility(thetaL, thetaR, TL, TR, D):
    # Compare both cell values and the two thresholds in Appendix C.
    # The onset of pore expansion can give a separate maximum between them.
    tc = 0.5 * (TL + TR)
    temp = Tm + tc
    gt = tc - temp * np.log1p(tc / Tm)
    hc = (dc * gt + L * tc / Tm) / g
    eq = np.where(tc < 0, retention(hc), N0)
    threshold = (ri * NC + (rw - ri) * eq) / rw if CAP_ON else eq
    lo = np.minimum(thetaL, thetaR)
    hi = np.maximum(thetaL, thetaR)
    candidates = np.stack([thetaL, thetaR, np.clip(eq, lo, hi), np.clip(threshold, lo, hi)])
    ks = phase(candidates, tc[None, :])[6]
    take_min = (thetaL <= thetaR) == (D >= 0)
    return np.where(take_min, np.min(ks, axis=0), np.max(ks, axis=0))


def harmonic(a, b):
    return 2 * a * b / np.maximum(a + b, 1e-300)


def fluxes(s, dx):
    n = len(s["theta"])
    q = np.zeros(n + 1)
    ef = np.zeros(n + 1)
    Jc = s["J"]
    Jf = 0.5 * (Jc[:-1] + Jc[1:])
    D = P["gravity_component"] - np.diff(s["h"]) / (dx * Jf)
    mobility = godunov_mobility(s["theta"][:-1], s["theta"][1:], s["T_C"][:-1], s["T_C"][1:], D)
    q[1:-1] = mobility * D
    H = rw * q
    lam = s["conductivity"]
    heat = -2 * np.diff(s["T_C"]) / (dx * (Jc[:-1] / lam[:-1] + Jc[1:] / lam[1:]))
    hlface = np.where(H[1:-1] >= 0, s["hl"][:-1], s["hl"][1:])
    ef[1:-1] = heat + hlface * H[1:-1]
    # Robin resistance includes the half-cell conduction to the actual surface.
    conductance = 1 / (
        (0.0 if P["top_type"] == "dirichlet" else 1 / P["h_top"])
        + dx * Jc[0] / (2 * s["conductivity"][0])
    )
    ef[0] = conductance * (P["coolant_T_C"] - s["T_C"][0])
    ef[-1] = 0.0
    if P["bottom_type"] == "dirichlet":
        ef[-1] = 2 * s["conductivity"][-1] / (dx * Jc[-1]) * (s["T_C"][-1] - P["bottom_T_C"])
    if P.get("bottom_water") == "head":
        # Use the upstream conductivity over the bottom half-cell. Water entering
        # from the reservoir (q < 0) also brings heat into the column.
        DB = P["gravity_component"] - (P.get("bottom_head", 0.0) - s["h"][-1]) / (0.5 * dx * Jc[-1])
        q[-1] = (P["Ksat"] if DB < 0 else s["K"][-1]) * DB
        hlB = cw * P["bottom_T_C"] + g * P.get("bottom_head", 0.0)
        ef[-1] += (hlB if q[-1] < 0 else s["hl"][-1]) * rw * q[-1]
        H = rw * q
    grav = P["gravity_component"] * g * 0.5 * (H[:-1] + H[1:]) * Jc
    return q, ef, grav


def residual(y, old, dt, dx):
    s = state(y)
    q, ef, grav = fluxes(s, dx)
    r = np.empty_like(y)
    r[:, 0] = s["theta"] - old["theta"] + dt * np.diff(q) / dx
    work = (PMAX if PMAX is not None else 0.0) * (
        s["J"] - old["J"]
    )  # work done on the external confinement by pore expansion (J/m3 of reference volume)
    r[:, 1] = (s["e"] - old["e"] + work + dt * np.diff(ef) / dx - dt * grav) / ES
    return r.ravel(), s, (q, ef, grav)


def admissible(y):
    if (
        not np.all(np.isfinite(y))
        or np.any(y[:, 0] <= RES + 1e-5)
        or (CAP_ON and PMAX is None and np.any(y[:, 0] >= min(N0, NC) - 1e-8))
        or np.any(y[:, 0] >= 1.2)
        or np.any((y[:, 1] >= 0) & (y[:, 0] >= N0 - 1e-8))
        or np.any(y[:, 1] * TS <= -20)
        or np.any(y[:, 1] * TS >= 30)
    ):
        return False
    s = state(y)
    # Near melting, the saturated branch can require more liquid than total water.
    return (
        np.all(np.isfinite(s["e"]))
        and np.all(s["reaction_Pa"] >= -1e-5)
        and np.all(s["theta_i"] >= -1e-12)
    )


def jacobian(y, old, dt, dx, r):
    flat = y.ravel()
    n = len(flat)
    J = np.zeros((7, n))
    eps = 1e-10
    # Each cell has two unknowns and couples only to its two neighbours.
    # Columns six positions apart have disjoint residuals.
    for color in range(6):
        cols = np.arange(color, n, 6)
        z = flat.copy()
        z[cols] += eps
        rr = residual(z.reshape(y.shape), old, dt, dx)[0]
        diff = (rr - r) / eps
        rows = 2 * (cols[None, :] // 2 - 1) + np.arange(6)[:, None]
        cc = np.broadcast_to(cols[None, :], rows.shape)
        mask = (rows >= 0) & (rows < n)
        J[(3 + rows - cc)[mask], cc[mask]] = diff[rows[mask]]
    return J


def step(yold, dt, dx, tol=P.get("newton_tol", 2e-10)):
    old = state(yold)
    y = yold.copy()
    hist = []
    for it in range(30):
        r, s, fl = residual(y, old, dt, dx)
        norm = np.max(abs(r))
        hist.append(float(norm))
        if norm < tol:
            if np.any(s["theta_i"] < -1e-12):
                raise RuntimeError("Negative ice content at convergence")
            return y, dict(iterations=it, residual=norm, history=hist), fl
        J = jacobian(y, old, dt, dx, r)
        delta = solve_banded((3, 3), J, -r, check_finite=False).reshape(y.shape)
        alpha = 1.0
        success = False
        for ls in range(22):
            trial = y + alpha * delta
            if admissible(trial):
                nt = np.max(abs(residual(trial, old, dt, dx)[0]))
                if nt < norm * (1 - 1e-4 * alpha) or nt < tol:
                    success = True
                    break
            alpha *= 0.5
        if not success:
            raise RuntimeError(
                json.dumps({"reason": "line_search", "residual": norm, "history": hist})
            )
        y = trial
    raise RuntimeError(json.dumps({"reason": "iteration_limit", "history": hist}))


def run(cells, dtmax, hours, tag):
    out = R / "results" / tag
    out.mkdir(parents=True, exist_ok=True)
    status = out / "status.json"
    if status.exists() and json.loads(status.read_text()).get("complete"):
        print("SKIP complete", tag, flush=True)
        return
    cfg = dict(
        flux="extremal mobility at arithmetic face temperature",
        capacity="enabled" if CAP_ON else "disabled: phase projection and multiplier removed",
        cells=cells,
        dtmax=dtmax,
        hours=hours,
        tag=tag,
        parameters=P,
        case=CASE,
        source_configuration=CFG,
        scope=(
            "physical capacity model" if CAP_ON and NC == NG else "formal capacity counterfactual"
        ),
        theta_s=N0,
        n_geom=NG,
        n_cap=NC,
        thermal_extension=THERM_EXT,
        p_max=PMAX,
        variant="confinement-limited (V7), SWCC scaled in expanded cells (sensitivity)",
    )
    (out / "configuration.json").write_text(json.dumps(cfg, indent=2))
    dx = P["length"] / cells
    xx = (np.arange(cells) + 0.5) * dx
    y = np.tile([P["initial_theta"], P["initial_T_C"] / TS], (cells, 1))
    if "initial_profiles" in CFG:
        import pandas as pd

        wm = pd.read_csv(R / CFG["initial_profiles"]["moisture"])
        tm = pd.read_csv(R / CFG["initial_profiles"]["temperature"])

        def cell_means(xp, values):
            xp = np.asarray(xp)
            values = np.asarray(values)
            ans = []
            for xc in xx:
                left = xc - dx / 2
                right = xc + dx / 2
                knots = np.r_[left, xp[(xp > left) & (xp < right)], right]
                ans.append(np.trapezoid(np.interp(knots, xp, values), knots) / dx)
            return np.array(ans)

        y[:, 0] = cell_means(wm["x_m"], wm["theta_water_equivalent_m3_m3_rhod1330"])
        y[:, 1] = cell_means(tm["x_m"], tm["temperature_C"]) / TS
    np.savez(out / "initial_state.npz", depth_m=xx, **state(y))
    t = CFG.get("initial_time_h", 0.0) * 3600.0
    dt = min(P.get("initial_step", 10.0), dtmax)
    targets = [
        h * 3600 for h in CFG["target_times_h"] if CFG.get("initial_time_h", 0.0) < h <= hours
    ]
    if hours * 3600 not in targets:
        targets.append(hours * 3600)
    targets = sorted(
        set(
            targets
            + (
                [
                    h * 3600
                    for h in np.arange(0.5, hours + 0.001, 0.5)
                    if h > CFG.get("initial_time_h", 0.0)
                ]
                if os.environ.get("SWR_DENSE") == "1"
                else []
            )
        )
    )
    idx = 0
    log = []
    failures = []
    mass0 = np.sum(y[:, 0]) * dx
    water_in = 0.0
    energy0 = np.sum(state(y)["e"]) * dx
    energy_supply = 0.0
    conf_work = 0.0
    start = time.time()
    count = 0
    try:
        while t < hours * 3600 - 1e-6:
            thisdt = min(dt, targets[idx] - t)
            old = y.copy()
            try:
                new, info, fl = step(old, thisdt, dx)
            except Exception as exc:
                record = {"time_s": t, "dt_s": thisdt, "error": str(exc)}
                failures.append(record)
                np.savez(
                    out / f"rejected_step_{len(failures)}.npz", state=old, time_s=t, dt_s=thisdt
                )
                (out / "rejected_steps.json").write_text(json.dumps(failures, indent=2))
                if thisdt < P.get("minimum_step", 0.05):
                    raise
                dt = thisdt * 0.5
                print("REJECT", tag, record, flush=True)
                continue
            y = new
            t += thisdt
            count += 1
            s = state(y)
            q, ef, grav = fl
            energy_supply += thisdt * (ef[0] - ef[-1] + dx * np.sum(grav))
            water_in += thisdt * (q[0] - q[-1])  # net water entering through the boundaries (m)
            conf_work += (PMAX if PMAX is not None else 0.0) * dx * np.sum(s["J"] - state(old)["J"])
            masserr = dx * np.sum(s["theta"]) - mass0 - water_in
            energyerr = dx * np.sum(s["e"]) - energy0 - energy_supply + conf_work
            row = dict(
                time_s=t,
                dt_s=thisdt,
                newton_iterations=info["iterations"],
                nonlinear_residual=info["residual"],
                mass_error_m=masserr,
                energy_error_J_m2=energyerr,
                min_gas=float(min(s["gas"])),
                min_T_C=float(min(s["T_C"])),
                min_effective_capacity=float(min(s["c_eq"])),
                max_reaction_Pa=float(max(s["reaction_Pa"])),
                max_volume_excess=float(max(s["volume_excess"])),
                heave_m=float(dx * np.sum(s["J"] - 1.0)),
                water_intake_m=float(water_in),
                confinement_work_J_m2=float(conf_work),
                net_heat_input_W_m2=float(ef[0] - ef[-1]),
                max_abs_water_flux_m_s=float(np.max(abs(q))),
                active_capacity_cells=int(np.sum(s["capacity_active"])),
            )
            log.append(row)
            if count % 500 == 0:
                print("PROGRESS", tag, count, round(t / 3600, 4), row, flush=True)
            if abs(t - targets[idx]) < 1e-5:
                h = t / 3600
                np.savez(
                    out / f"profile_{h:g}h.npz",
                    depth_m=xx,
                    water_flux_m_s=q,
                    energy_flux_W_m2=ef,
                    **s,
                )
                print("SNAPSHOT", tag, h, "hours", flush=True)
                idx += 1
            dt = min(dtmax, thisdt * 1.3) if info["iterations"] < 8 else min(dtmax, thisdt)
        stats = dict(
            complete=True,
            steps=count,
            rejected_steps=len(failures),
            wall_seconds=time.time() - start,
            final_hours=t / 3600,
            max_abs_mass_error_m=max(abs(r["mass_error_m"]) for r in log),
            max_abs_energy_error_J_m2=max(abs(r["energy_error_J_m2"]) for r in log),
            max_residual=max(r["nonlinear_residual"] for r in log),
            minimum_gas_fraction=min(r["min_gas"] for r in log),
            minimum_effective_capacity=min(r["min_effective_capacity"] for r in log),
            energy_supply_J_m2=energy_supply,
            confinement_work_J_m2=conf_work,
            final_heave_m=float(dx * np.sum(state(y)["J"] - 1.0)),
        )
        status.write_text(json.dumps(stats, indent=2))
        (out / "steps.json").write_text(json.dumps(log))
        print("COMPLETE", tag, stats, flush=True)
    except BaseException as exc:
        np.savez(out / "failure_state.npz", state=y, time_s=t)
        status.write_text(
            json.dumps(
                dict(complete=False, time_s=t, error=str(exc), traceback=traceback.format_exc()),
                indent=2,
            )
        )
        (out / "steps.json").write_text(json.dumps(log))
        raise


if __name__ == "__main__":
    pa = argparse.ArgumentParser()
    pa.add_argument("--cells", type=int, default=20)
    pa.add_argument("--dt", type=float, default=300)
    pa.add_argument("--hours", type=float, default=1)
    pa.add_argument("--tag", default="smoke")
    args = pa.parse_args()
    run(args.cells, args.dt, args.hours, args.tag)
