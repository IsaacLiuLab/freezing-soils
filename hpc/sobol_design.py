"""Build the two seven-column matrices for the Saltelli design.

The input distributions match those in the Latin hypercube ensemble.
A scrambled 14-dimensional Sobol sequence gives 1024 paired rows.
The first seven coordinates form A and the last seven form B.
The rigid model uses the first 512 rows and the 1 MPa model uses 128."""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import qmc

INPUTS = ["omega", "Ks_f", "alpha_f", "kgrain_f", "dn", "dtheta0", "dTcold"]
lg = lambda u, a, b: np.exp(np.log(a) + u * (np.log(b) - np.log(a)))


def transform(U):
    return np.column_stack(
        [
            5 + 4 * U[:, 0],
            lg(U[:, 1], 0.5, 2),
            lg(U[:, 2], 0.8, 1.25),
            lg(U[:, 3], 0.75, 4 / 3),
            -0.02 + 0.04 * U[:, 4],
            -0.01 + 0.02 * U[:, 5],
            -0.3 + 0.6 * U[:, 6],
        ]
    )


U = qmc.Sobol(d=14, scramble=True, seed=20261006).random_base2(m=10)
A, B = transform(U[:, :7]), transform(U[:, 7:])
D = pd.DataFrame(
    {
        "j": np.arange(len(U)),
        **{f"A_{c}": A[:, i] for i, c in enumerate(INPUTS)},
        **{f"B_{c}": B[:, i] for i, c in enumerate(INPUTS)},
    }
)
out = Path(__file__).resolve().parents[1] / "calc" / "sobol_design.csv"
D.to_csv(out, index=False)
print(out, D.shape)
print(D.describe().loc[["min", "max"]].round(4).T.to_string())
