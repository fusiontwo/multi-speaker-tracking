"""Execute a registered speech baseline recipe, keep its command, exit code and costs."""

import argparse
import glob
import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def expand(tokens, bindings):
    result = []
    for token in tokens:
        if token.startswith("args:"):
            values = bindings[token[5:]]
            if (
                not isinstance(values, list)
                or not values
                or not all(isinstance(arg, str) and arg for arg in values)
            ):
                raise ValueError(f"{token[5:]} must be a nonempty list of strings")
            result.extend(values)
            continue
        value = token.format_map(bindings)
        if token.startswith("glob:"):
            matches = sorted(glob.glob(value[5:]))
            if not matches:
                raise FileNotFoundError(value[5:])
            result.extend(matches)
        else:
            result.append(value)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", nargs="?", default="list")
    parser.add_argument(
        "--bindings",
        type=Path,
        help="JSON object of local asset paths and environment paths",
    )
    parser.add_argument("--receipt", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    recipes = json.loads((ROOT / "configs/reproduction_recipes.json").read_text())
    if args.recipe == "list":
        for name, r in recipes.items():
            print(name, r["scope"], sep="\t")
        return
    recipe = recipes[args.recipe]
    bindings = json.loads(args.bindings.read_text()) if args.bindings else {}
    cmd = expand(recipe["argv"], bindings)
    if args.dry_run:
        print(json.dumps(cmd))
        return
    if not args.receipt:
        parser.error("--receipt is required for execution")
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({k: v.format_map(bindings) for k, v in recipe.get("env", {}).items()})
    start = time.monotonic()
    observations = []
    gpu = shutil.which("nvidia-smi") if recipe.get("gpu") else None
    with (
        args.receipt.open("x") as dest,
        args.receipt.with_suffix(".log").open("x") as log,
    ):
        proc = subprocess.Popen(
            cmd, stdout=log, stderr=subprocess.STDOUT, env=env, cwd=ROOT
        )
        while proc.poll() is None:
            if gpu:
                r = subprocess.run(
                    [
                        gpu,
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                )
                if r.returncode == 0:
                    observations.append(
                        [
                            list(map(int, line.split(",")))
                            for line in r.stdout.splitlines()
                        ]
                    )
            try:
                proc.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
        elapsed = time.monotonic() - start
        json.dump(
            dict(
                recipe=args.recipe,
                scope=recipe["scope"],
                argv=cmd,
                exit_code=proc.returncode,
                elapsed_with_load_seconds=elapsed,
                child_peak_rss_kib=resource.getrusage(
                    resource.RUSAGE_CHILDREN
                ).ru_maxrss,
                device_samples_util_pct_and_used_MiB=observations,
                telemetry_scope="device-wide samples at approximately one second; includes co-resident allocations",
                declared_environment=recipe.get("env", {}),
            ),
            dest,
            indent=1,
        )
    raise SystemExit(proc.returncode)


if __name__ == "__main__":
    main()
