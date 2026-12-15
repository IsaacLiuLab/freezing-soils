"""Check archived reference values and, optionally, a fresh open-system run."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import os
import numpy as np

root = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--rerun', action='store_true', help='compare a completed local run with the archived reference')
parser.add_argument('--core', action='store_true', help='skip the literature-dependent full table check')
args = parser.parse_args()
def check(test, description):
    if not test:
        raise ValueError(description)
    print('OK', description)

def read(folder):
    status = json.loads((folder / 'status.json').read_text())
    check(status['complete'] and status['final_hours'] == 72, str(folder.name) + ' complete through 72 h')
    with np.load(folder / 'profile_72h.npz', allow_pickle=False) as a:
        check(a['J'].size == 640, '640 grid cells')
        heave = 100.0 * np.mean(a['J'] - 1.0)
        check(abs(heave - status['final_heave_m'] * 1000) < 1e-8, 'heave from stretch agrees with status (mm)')
        check(abs(heave - 2.4) <= 0.05, 'heave rounds to 2.4 mm')
        return heave, {key:a[key] for key in ['theta', 'theta_l', 'T_C', 'J']}

tag = 'open_base_n640_dt60'
ref = root/'hpc_results'/'open'/tag
h,fields = read(ref)
print('Archived heave (mm)', h)
if args.rerun:
    fresh = root/'calc'/'results'/tag
    new,actual = read(fresh)
    check(abs(h-new) < 1e-4, 'heave difference below 0.0001 mm')
    failures = []
    for k in fields:
        bad = np.flatnonzero(~np.isclose(actual[k],fields[k],rtol=1e-5,atol=1e-6,equal_nan=False))
        if bad.size:
            failures.append((k, bad.tolist()))
        print(k, 'max absolute difference', np.max(abs(actual[k]-fields[k])))
    if failures:
        print('Outside strict profile tolerance (zero-based indices)',failures)
if not args.core:
    import pandas as pd
    with np.load(root/'calc/results/v640_watanabe_0p46_rigid/profile_48h.npz',allow_pickle=False) as a:
        p = float(a['reaction_Pa'].max()) / 1e6
        check(round(p)==75, 'peak ice pressure rounds to 75 MPa')
    t = pd.read_csv(root/'analysis/tdr_probe_rmse.csv')
    x = t[(t.case=='watanabe_0p46') & (t.subset=='probes_above_10cm')].set_index('run')
    for k,y in [('v640_rigid',0.136),('v640_p1MPa',0.004)]:
        check(x.loc[k,'n']==2 and round(x.loc[k,'rmse'],3)==y, k+' shallow TDR RMSE '+str(y))
    table = subprocess.check_output([sys.executable,'-X','utf8',str(root/'tables/make_table3.py')],encoding='utf-8')
    check(table.strip()==(root/'tables/table3.md').read_text(encoding='utf-8').strip(),'all rows of Table 3 match the archived text')
    data = pd.read_csv(root/'analysis/revision/water_balance_series.csv')
    vals=data[data.tag==tag].sort_values('time_h')
    check(len(vals)==144 and np.allclose(vals.time_h,np.arange(.5,72.5,.5)),'half-hour series')
    check(abs(vals.iloc[-1].heave-h)<1e-8,'heave matches the water balance')
    check(np.max(abs(vals.intake-vals.S_unfrozen-vals.S_frozen))<1e-9,'water intake equals total change in storage (mm)')


if args.rerun and failures:
    sys.exit('Strict profile check failed. See NUMERICAL_CHECKS.md for the observed platform difference.')
