#!/usr/bin/env python
import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def find_conda():
    exe = os.environ.get("CONDA_EXE") or shutil.which("conda")
    if not exe:
        sys.exit("conda not found. Add it to PATH or set the CONDA_EXE variable.")
    return exe


def env_python(env, conda):
    """Return the python interpreter for a conda env name, or a direct path to an interpreter."""
    if Path(env).is_file():
        return str(env)
    out = subprocess.run([conda, "env", "list", "--json"],
                         capture_output=True, text=True, check=True)
    for prefix in json.loads(out.stdout)["envs"]:
        if Path(prefix).name == env:
            py = Path(prefix) / ("python.exe" if os.name == "nt" else "bin/python")
            if py.exists():
                return str(py)
    sys.exit(f"Environment '{env}' not found on this machine. "
             f"Create it, or override it with --env {env}=<name or path to python>.")


def main():
    ap = argparse.ArgumentParser(description="Run a multi-environment pipeline",
                                 allow_abbrev=False)
    ap.add_argument("--config", default=str(ROOT / "pipeline.json"))
    ap.add_argument("--start-from", help="Name of the step to start from (to resume)")
    ap.add_argument("--work-dir", default=str(ROOT / "outputs"))
    ap.add_argument("--env", action="append", default=[], metavar="OLD=NEW",
                    help="Override an environment name or interpreter path for this machine")
    args, extra = ap.parse_known_args()      # extra = arguments to forward

    overrides = dict(item.split("=", 1) for item in args.env)
    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)

    with open(args.config) as f:
        steps = json.load(f)["steps"]

    conda = find_conda()
    started = args.start_from is None

    for step in steps:
        if not started:
            started = step["name"] == args.start_from
            if not started:
                print(f"Skipping {step['name']}")
                continue

        env = overrides.get(step["env"], step["env"])
        python = env_python(env, conda)
        fmt = {"root": str(ROOT), "work": str(work)}
        step_args = [a.format(**fmt) for a in step.get("args", [])]
        forwarded = extra if step.get("forward", True) else []
        cmd = [python, str(ROOT / step["script"]), *step_args, *forwarded]

        print(f"\n>>> [{step['name']}] {' '.join(cmd)}", flush=True)
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"Step '{step['name']}' failed (exit code {result.returncode}). "
                     f"Fix it, then resume with --start-from {step['name']}")

    print("\nAll steps completed.")


if __name__ == "__main__":
    main()