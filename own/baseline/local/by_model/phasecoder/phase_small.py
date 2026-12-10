"""Apply both frozen equal-step Small-model training endpoints to identical real test inputs."""

import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase_replay as replay  # noqa: E402
import phasecoder_1p5m_eval_20261202 as small  # noqa: E402


def restore(checkpoint, digest):
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == digest
    # The training file stores (params, Adam state); the original prediction loader accepts just params.
    with np.load(checkpoint, allow_pickle=False) as z:
        names = z["__names__"].tolist()
        params = {k[3:]: z[f"{i:04d}"] for i, k in enumerate(names) if k.startswith("[0]")}
    assert sum(t.size for t in params.values()) == 1533253
    native = small.RetrainModel()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "params.npz"
        np.savez(
            path,
            __names__=np.array(list(params)),
            **{f"{i:04d}": v for i, v in enumerate(params.values())},
        )
        native.model, native.hp, native.state_digest = small.R.load_trained_model(path)
    native.ckpt = checkpoint
    native.ckpt_sha = digest
    return native


def run():
    replay.evaluation.ensure_env("A")
    root = small.R.OUT / "sprint-finite-clean"
    validation = json.loads(
        (replay.BASE / "audit/sprint-20261208/phase-fixed-validation.json").read_bytes()
    )
    results = {}
    for arm in ("fixed", "redrawn"):
        source = root / f"{arm}-99168.npz"
        prior = validation["runs"][arm]
        native = restore(source, prior["sha256"])
        rsl = replay.replay_rsl(native, replay.evaluation.RSL_TEST_META)
        locata = replay.replay_locata(native)
        native.check_checkpoint_unchanged()
        results[arm] = dict(
            checkpoint=source.name,
            sha256=prior["sha256"],
            params_digest=native.state_digest,
            synthetic_validation_acc10=prior["native"]["acc10"],
            rsl=rsl["summary"],
            locata=locata["pooled"],
            recordings={
                split: {
                    k: {f: r[f] for f in ("speech", "predicted", "hits", "error_sum_deg")}
                    for k, r in res["records"].items()
                }
                for split, res in [("locata", locata), ("rsl", rsl)]
            },
        )
    out = replay.HERE / "phase-small-real.json"
    temp = out.with_suffix(".pending")
    temp.write_text(
        json.dumps(
            dict(
                scope="Both 99,168-step local endpoints of the fixed/redrawn clean-data continuation. Independent Small weights. Same unamplified PCM, source masks, code and conditional aggregation as the released 6M replay.",
                parameters=1533253,
                results=results,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    temp.replace(out)


if __name__ == "__main__":
    run()
