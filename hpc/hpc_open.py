"""UVA HPC (SLURM array) driver, 2026-10-15: open-system freezing test of Ming and Li (2015) (case calc/cases/ming2015_open.json),
with ice bands in an open system. Water supply at the base (pressure head bottom_head), 72 h.
Base setting: source hydraulic closure k = k0 kr(S_total) (1 + |T|)^-8 (Ming and Li 2015, Eq. 22; conductivity_model
power_temperature), p_max = sigma + P_sep = 0.15 MPa (their Eq. 12), bottom_head -0.5 m (keeps the unfrozen soil just below full
saturation, which the model requires; cryosuction heads in the frozen zone are 10-300 m).
  0-4   base, 80/160/320/640/1280 cells, dt_max 60 s           (mesh)
  5     base, 320 cells, dt_max 30 s                            (time step)
  6     non-deformable skeleton (no p_max), 320 cells
  7     p_max = 1 MPa (value used for the closed columns), 320 cells
  8     closure of the closed columns (Mualem kr x 10^(-7 v_i/(n0-theta_r))), p_max 0.15 MPa, 320 cells
  9     bottom_head -1.0 m, 320 cells                           (boundary head)
  10    porosity 0.315 (e0 = 0.46 of the source simulation; initial degree of saturation 0.92 instead of 0.77), 320 cells
Common: initial_step 0.1 s, minimum_step 1e-5 s, dense output (profiles every 0.5 h). No automatic retry: a failed run keeps its
directory and status.json.  Output calc/results/open_<label>_n<N>_dt<dt>/.  Usage: python hpc_open.py <task_id>"""
import json, os, subprocess, sys, time
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "calc"
BASE = {"initial_step": 0.1, "minimum_step": 1e-5, "bottom_head": -0.5, "conductivity_model": "power_temperature", "beta_k": -8.0, "p_max": 1.5e5}
def job(label, n=320, dt=60, **o):
    d = dict(BASE); d.update(o); return label, n, dt, {k: v for k, v in d.items() if v is not None}
JOBS = ([job("base", n) for n in (80, 160, 320, 640, 1280)] + [job("base", 320, 30), job("rigid", p_max=None), job("p1MPa", p_max=1e6),
        job("mualem", conductivity_model=None, beta_k=None), job("head1m", bottom_head=-1.0), job("n0315", porosity=0.315)])

if __name__ == "__main__":
    label, n, dt, o = JOBS[int(sys.argv[1])]
    tag = f"open_{label}_n{n}_dt{dt:g}"; st = R / "results" / tag / "status.json"
    if st.exists() and json.loads(st.read_text()).get("complete"):
        print(tag, "skip (complete)"); sys.exit(0)
    env = {**os.environ, "SWR_CASE": "ming2015_open", "SWR_OVERRIDE": json.dumps(o), "SWR_DENSE": "1",
           "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    (R / "results" / tag).mkdir(parents=True, exist_ok=True); t0 = time.time()
    with (R / "results" / tag / "stdout.log").open("w") as f:
        p = subprocess.run([sys.executable, str(R / "solver" / "multicase_bounded.py"), "--cells", str(n), "--dt", str(dt), "--hours", "72", "--tag", tag],
                           env=env, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
    print(tag, json.dumps(o), "returncode", p.returncode, "wall", round(time.time() - t0), "s", flush=True)
    sys.exit(p.returncode)
