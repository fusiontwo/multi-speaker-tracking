"""Check a training volume's byte budget, including concurrent capture at 16 kHz x 16 x S32."""
import argparse
import json
import shutil
from pathlib import Path


def nonnegative(value):
    value = int(value)
    if value < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("volume", type=Path)
    for name in ("data", "checkpoints", "temporary", "reserve"):
        parser.add_argument(f"--{name}", type=nonnegative, required=True, help="bytes")
    parser.add_argument("--capture-seconds", type=nonnegative, required=True,
                        help="upper bound on overlapping recording in this segment")
    args = parser.parse_args()
    budget = {k: getattr(args, k) for k in ("data", "checkpoints", "temporary", "reserve")}
    budget["concurrent_capture"] = args.capture_seconds * 16_000 * 16 * 4
    free = shutil.disk_usage(args.volume).free
    needed = sum(budget.values())
    print(json.dumps({"volume": str(args.volume.resolve()), "free": free, "needed": needed,
                      "budget": budget, "fits": free >= needed}), flush=True)
    return 0 if free >= needed else 1


if __name__ == "__main__":
    raise SystemExit(main())
