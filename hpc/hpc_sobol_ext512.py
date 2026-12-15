"""Extension of the Saltelli runs from N = 128 to N = 512 for the non-deformable (rigid) model only (at N = 128
the rigid indices of unfrozen water at z1 have 95 % intervals up to +-0.38). The design rows 0-127 are already run;
this driver runs rows 128-511 of calc/sobol_design.csv with the same solver, mesh and tag names as hpc/hpc_sobol.py, so
sobol_analysis.py can read N = 512 (rigid) next to N = 128 (1 MPa).
Task id k in [0, 2 * 9 * 384): j = 128 + k % 384, then matrix (A, B, AB0..AB6) and column (Watanabe 0.46, Zhou 0.325).
Usage: python hpc_sobol_ext512.py <task_id>   (no automatic retry; complete runs are skipped)"""
import os, sys
from pathlib import Path
os.environ.setdefault("SOBOL_N", "512")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hpc_sobol as hs
J0, NEW = 128, 384

def task_index(k):
    j = J0 + k % NEW; r = k // NEW; mat = r % 9; case = r // 9            # case 0 Watanabe, 1 Zhou
    # index into hpc_sobol.task() with N = 512 and model "rigid" (model index 0)
    return j + 512 * (mat + 9 * (0 + 2 * case))

if __name__ == "__main__":
    k = int(sys.argv[1]); assert 0 <= k < 2 * 9 * NEW
    case, model, mat, j, _ = hs.task(task_index(k)); assert model == "rigid" and j >= J0
    sys.exit(hs.run(task_index(k)))
