"""Reproduce every result, figure and results/summary.json (about 5-6 min on an 8-core laptop)."""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = ["s01_verification.py", "s02_calibration.py", "s03_heterogeneous_flow.py", "s04_design_study.py",
         "s05_capsule.py", "s06_animation.py", "build_summary.py"]

if __name__ == "__main__":
    t0 = time.time()
    times = {}
    for s in STEPS:
        t = time.time()
        print(f"== {s}", flush=True)
        subprocess.run([sys.executable, str(HERE / s)], check=True, cwd=HERE)
        times[s] = time.time() - t
    total = time.time() - t0
    import json
    p = HERE.parent / "results" / "summary.json"
    d = json.loads(p.read_text())
    d["runtime"] = {"steps_s": times, "total_s": total}
    p.write_text(json.dumps(d, indent=2))
    print(f"all done in {total:.0f} s")
