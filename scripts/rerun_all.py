"""Provenance-recording driver for the corrected (filtered-volume) rerun.

Runs each optimisation script for one config, recording for every run the
exact command, git commit, whether tracked code was clean, environment
versions, thread settings, wall-clock runtime and exit code, into
results/rerun_log_<config>.json.

Usage: python scripts/rerun_all.py --config configs/local.yaml
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import platform
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ["run_topopt.py", "postprocess_stress.py", "verify_sensitivity.py",
           "volume_fraction_study.py", "penalization_study.py", "filter_radius_study.py",
           "mesh_study.py"]


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def env_info() -> dict:
    import dolfinx, numpy, petsc4py, scipy  # noqa: E401
    return {"python": sys.version.split()[0], "executable": sys.executable,
            "dolfinx": dolfinx.__version__, "petsc4py": petsc4py.__version__,
            "numpy": numpy.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "machine": platform.machine(),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "lockfile": "conda-osx-arm64.lock"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    tag = pathlib.Path(args.config).stem
    log_path = ROOT / "results" / f"rerun_log_{tag}.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else {"runs": []}
    log["environment"] = env_info()
    for script in (args.only or SCRIPTS):
        cmd = [sys.executable, f"scripts/{script}", "--config", args.config]
        dirty = git("status", "--porcelain", "--", "src", "scripts", "configs")
        start = dt.datetime.now().astimezone().isoformat(timespec="seconds")
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        runtime = time.perf_counter() - t0
        rec = {"script": script,
               "command": f"python scripts/{script} --config {args.config}",
               "commit": git("rev-parse", "HEAD"), "code_tree_clean": dirty == "",
               "started": start, "runtime_s": round(runtime, 2), "exit_code": proc.returncode,
               "stderr_tail": proc.stderr[-1500:] if proc.returncode else ""}
        log["runs"] = [r for r in log["runs"] if r["script"] != script] + [rec]
        log_path.write_text(json.dumps(log, indent=2) + "\n")
        print(f"[{tag}] {script}: exit={proc.returncode} runtime={runtime:.1f}s", flush=True)


if __name__ == "__main__":
    main()
