"""Run rows 128 to 511 of the Saltelli design for the rigid column.

The first 128 rows of both models come from hpc_sobol.py. Each column
has nine matrices (A, B and seven hybrids) with 384 additional rows."""

import os
import sys
from pathlib import Path

# Task offsets in this extension assume exactly 512 rows per matrix.
if os.environ.get("SOBOL_N", "512") != "512":
    sys.exit("Unset SOBOL_N or set it to 512 for the rigid extension.")
os.environ.setdefault("SOBOL_N", "512")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpc_sobol as hs

J0, NEW = 128, 384


def task_index(k):
    j = J0 + k % NEW
    r = k // NEW
    mat = r % 9
    case = r // 9  # case 0 Watanabe, 1 Zhou
    # index into hpc_sobol.task() with N = 512 and model "rigid" (model index 0)
    return j + 512 * (mat + 9 * (0 + 2 * case))


if __name__ == "__main__":
    if len(sys.argv) != 2 or not sys.argv[1].isdecimal() or int(sys.argv[1]) >= 2 * 9 * NEW:
        sys.exit(f"Usage: python hpc/hpc_sobol_ext512.py TASK (0 to {2 * 9 * NEW - 1})")
    k = int(sys.argv[1])
    case, model, mat, j, _ = hs.task(task_index(k))
    if model != "rigid" or j < J0:
        raise RuntimeError(f"Unexpected sample for task {k}: {model}, row {j}")
    sys.exit(hs.run(task_index(k)))
