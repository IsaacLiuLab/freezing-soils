"""Mesh-and-step refinement of the similarity benchmark with the unchanged production solver
(solver/multicase_analytic_centered.py, tolerance 2e-10). dt_max proportional to dx (240 s at 25 cells)."""
import json, os, subprocess, sys, time, concurrent.futures
from pathlib import Path
R = Path(__file__).resolve().parents[1]
MESH = {25: 240.0, 50: 120.0, 100: 60.0, 200: 30.0, 400: 15.0, 800: 7.5}
def run(n):
    tag = f"similarity_n{n}"
    st = R / "results" / tag / "status.json"
    if st.exists() and json.loads(st.read_text()).get("complete"):
        return tag, "skip"
    env = {**os.environ, "SWR_CASE": "similarity_benchmark", "SWR_OVERRIDE": "{}", "SWR_DENSE": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
    t0 = time.time(); (R / "results" / tag).mkdir(parents=True, exist_ok=True)
    with (R / "results" / tag / "stdout.log").open("w") as f:
        p = subprocess.run([sys.executable, str(R / "solver" / "multicase_analytic_centered.py"), "--cells", str(n), "--dt", str(MESH[n]), "--hours", "96", "--tag", tag],
                           env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
    return tag, p.returncode, round(time.time() - t0)
if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for r in ex.map(run, sorted(MESH, reverse=True)):
            print(r, flush=True)
