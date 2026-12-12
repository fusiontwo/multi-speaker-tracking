"""Run a frozen Small evaluator with the same Nyquist phase convention used during training."""

import argparse
from functools import wraps
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import jax

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_nyquist import canonical
from phase_room_continue import R, digest

EVALUATORS = dict(
    held="phase_verify_endpoints.py",
    ladder="phase_measured_eval.py",
    real="phase_small_endpoint.py",
    detection="phase_noisy_pair.py",
)


def run(method, args, receipt):
    path = Path(__file__).with_name(EVALUATORS[method])
    utils = R.import_official()[-1]
    original = utils.get_mag_phase_features
    calls = 0

    @wraps(original)
    def normalized(*args, **kwargs):
        nonlocal calls
        calls += 1
        return canonical(original(*args, **kwargs))

    with (
        patch.object(utils, "get_mag_phase_features", normalized),
        patch.object(sys, "argv", [str(path), *args]),
    ):
        runpy.run_path(str(path), run_name="__main__")
    if not calls:
        raise RuntimeError("The evaluator bypassed the selected frontend")
    receipt.write_text(
        json.dumps(
            dict(
                evaluator=path.name,
                evaluator_sha256=digest(path),
                frontend_sha256=digest(Path(__file__).with_name("phase_nyquist.py")),
                jax_backend=jax.default_backend(),
                frontend_calls_including_jit_traces=calls,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--receipt", required=True, type=Path)
    p.add_argument("method", choices=list(EVALUATORS))
    p.add_argument("args", nargs=argparse.REMAINDER)
    run(**vars(p.parse_args()))
