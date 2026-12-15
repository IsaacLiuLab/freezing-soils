"""Read the published profiles and select observations for the column tests."""
from pathlib import Path
import numpy as np
import pandas as pd

OBS = Path(__file__).resolve().parents[1] / "data" / "obs"
_W = pd.read_csv(OBS / "watanabe_48h_digitized.csv")
_Z = {
    "zhou_0p325": pd.read_csv(OBS / "zhou_0p325_digitized.csv"),
    "zhou_0p16": pd.concat([pd.read_csv(OBS / name) for name in
                          ("zhou_0p16_digitized.csv", "zhou_dry_added.csv")])
}
_MZ = pd.read_csv(OBS / "mizoguchi_observed.csv")
_MP = pd.read_csv(OBS / "kanagawa_published_simulation.csv")


def watanabe(case, var):
    """var in {'total', 'unfrozen'}; returns (experiment DataFrame[x_m, value], published DataFrame[x_m, value])."""
    g = _W[(_W.case == case) & (_W.variable == var)]
    e = g[g.group == "experiment"][["x_m", "theta"]].rename(columns={"theta": "value"})
    p = g[g.group != "experiment"][["x_m", "theta"]].rename(columns={"theta": "value"}).sort_values("x_m")
    lo, hi = max(0.35 / 320, p.x_m.min()), min(0.35 - 0.35 / 320, p.x_m.max())
    return e[(e.x_m >= lo) & (e.x_m <= hi)].sort_values("x_m"), p

def zhou(case, t, var, x_centres=None):
    """var in {'total', 'unfrozen', 'ice', 'temperature'}; experiment points within the model cell-centre range."""
    d = _Z[case]; g = d[(d.time_h == t) & (d.variable == var)]
    e = g[g.group == "experiment"][["x_m", "value"]].sort_values("x_m")
    p = g[g.group == "published"][["x_m", "value"]].sort_values("x_m")
    if x_centres is not None:
        e = e[(e.x_m >= x_centres[0]) & (e.x_m <= x_centres[-1])]
    return e, p

def rmse(x_model, y_model, e):
    r = np.interp(e.x_m.values, x_model, y_model) - e.value.values
    return float(np.sqrt(np.mean(r ** 2))), int(len(r))

def mizoguchi(t):
    """1 cm slice measurements (slice centres, observed column) and Dall'Amico et al. (2011) published curve."""
    o = _MZ[_MZ.time_h == t].sort_values("depth_m"); p = _MP[_MP.time_h == t].sort_values("depth_mm")
    return o[["depth_m"]].rename(columns={"depth_m": "x_m"}).assign(value=o.observed.values), pd.DataFrame(dict(x_m=p.depth_mm.values / 1000, value=p.theta_total_reported.values))
def slice_rmse(x_model, y_model, e, length, width=0.01):
    ed = np.linspace(0, length, len(x_model) + 1); pred = []
    for zc in e.x_m:
        w = np.maximum(0, np.minimum(zc + width / 2, ed[1:]) - np.maximum(zc - width / 2, ed[:-1])); pred.append(np.sum(w * y_model) / width)
    r = np.array(pred) - e.value.values; return float(np.sqrt(np.mean(r ** 2))), int(len(r))

# Watanabe et al. (2013) measured unfrozen water with seven TDR probes 5 cm apart; the other unfrozen water values in
# their Fig. 3 (replotted by Stuurop et al. 2021) were interpolated between the probes from temperature.
WAT_PROBES = np.array([0.025, 0.075, 0.125, 0.175, 0.225, 0.275, 0.325])
def is_probe(x_m):
    """True for Watanabe unfrozen water values at a TDR probe (digitized depths 2.74, 7.65, 12.83, ... cm)."""
    x = np.atleast_1d(np.asarray(x_m, float))
    return np.min(np.abs(x[:, None] - WAT_PROBES[None, :]), axis=1) < 0.006
