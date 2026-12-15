"""Saltelli design for first-order and total Sobol indices of the seven ensemble inputs (run once on HPC, seconds).
Inputs and distributions are those of the Latin-hypercube ensemble: omega U(5, 9); K_s factor, alpha factor and
grain-conductivity factor log-uniform on (0.5, 2), (0.8, 1.25), (0.75, 4/3); dn U(-0.02, 0.02); dtheta0 U(-0.01, 0.01);
dTcold U(-0.3, 0.3); independent. A scrambled Sobol sequence (seed 20261006) of dimension 2k = 14 gives N_max = 1024 rows of the
matrices A (first 7 columns) and B (last 7). Runs use the first N rows (N = 128 in stage 1; extensible to 256, 512 by using more rows).
Output calc/sobol_design.csv: j, A_<input> (7 columns), B_<input> (7 columns)."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import qmc
INPUTS = ["omega", "Ks_f", "alpha_f", "kgrain_f", "dn", "dtheta0", "dTcold"]
lg = lambda u, a, b: np.exp(np.log(a) + u * (np.log(b) - np.log(a)))
def transform(U):
    return np.column_stack([5 + 4 * U[:, 0], lg(U[:, 1], .5, 2), lg(U[:, 2], .8, 1.25), lg(U[:, 3], .75, 4 / 3),
                            -0.02 + 0.04 * U[:, 4], -0.01 + 0.02 * U[:, 5], -0.3 + 0.6 * U[:, 6]])
U = qmc.Sobol(d=14, scramble=True, seed=20261006).random_base2(m=10)
A, B = transform(U[:, :7]), transform(U[:, 7:])
D = pd.DataFrame({"j": np.arange(len(U)), **{f"A_{c}": A[:, i] for i, c in enumerate(INPUTS)}, **{f"B_{c}": B[:, i] for i, c in enumerate(INPUTS)}})
out = Path(__file__).resolve().parents[1] / "calc" / "sobol_design.csv"; D.to_csv(out, index=False)
print(out, D.shape); print(D.describe().loc[["min", "max"]].round(4).T.to_string())
