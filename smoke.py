import json
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
env = dict(os.environ, SWR_CASE='zhou_0p325',
           SWR_OVERRIDE=json.dumps(dict(initial_step=0.1, minimum_step=1e-5)))
subprocess.run([sys.executable, str(root/'calc/solver/multicase_bounded.py'),
                '--cells','32','--dt','15','--hours','0.25','--tag','smoke_short'],
               cwd=root, env=env, check=True)
status = json.loads((root/'calc/results/smoke_short/status.json').read_text())
if not status['complete'] or abs(status['final_hours'] - 0.25) > 1e-8:
    raise RuntimeError(status)
print('Short run completed at 0.25 h.')
