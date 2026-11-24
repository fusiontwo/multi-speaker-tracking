"""Run one full LibriCSS recording through the Interspeech 2025 author evaluator."""

import argparse
import importlib.util
import json
import os
import resource
import runpy
import sys
import time
import types
from pathlib import Path

from baselines.spatiospectral_diarization.run import REPOS, ROOT, WEIGHT_SHA
from evaluation.io import digest


def database(session, *, author_reference=False):
    # The released evaluator pads a spatial diagnostic to the reference speaker count.
    # Its three estimators accept an empty reference, and the scorer reads the release
    # transcription independently. Keep the old database for explicit archival replay.
    turns = session["utterances"] if author_reference else []
    # Match the author's LibriCSS database constructor for the reference RTTM.
    starts = [int(turn["start"] * 16000) for turn in turns]
    sizes = [int((turn["end"] - turn["start"]) * 16000) for turn in turns]
    (source,) = session["recordings"][0]["audio_paths"]
    metadata = {
        "speaker_id": [turn["speaker"] for turn in turns],
        "onset": {"original_source": starts},
        "num_samples": {"original_source": sizes},
        "audio_path": {"observation": source},
    }
    return {"datasets": {"libricss": {session["session"]: metadata}}}


def local_paths():
    for name in REPOS:
        sys.path.insert(0, str(ROOT / "vendor" / name))
    checkpoint = (
        ROOT
        / "vendor/speaker_reassignment/speaker_reassignment/yellow_inherent_elephant_ckpt_500000.pth"
    )
    if digest(checkpoint) != WEIGHT_SHA:
        raise ValueError("Released embedding checkpoint mismatch")
    if importlib.util.find_spec("padercontrib") is None:
        # The release imports its cluster path translator even with both cluster
        # flags off. Raise on use so a local run cannot silently translate paths.
        def disabled(*args, **kwargs):
            raise RuntimeError(
                "The local LibriCSS recipe disables cluster path translation"
            )

        for name in (
            "padercontrib",
            "padercontrib.database",
            "padercontrib.database.iterator",
        ):
            sys.modules[name] = types.ModuleType(name)
        sys.modules["padercontrib.database.iterator"].PrefixCorrector = disabled


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("session")
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--resume-interrupted",
        action="store_true",
        help="Resume a pre-output interruption with a byte-identical session database",
    )
    parser.add_argument("--author-reference", action="store_true", help="Replay the archived evaluator with reference turns in its database")
    a = parser.parse_args()
    with a.manifest.open() as f:
        (session,) = (
            s
            for s in map(json.loads, f)
            if s["dataset"] == "libricss" and s["session"] == a.session
        )
    local_paths()
    out = a.out.resolve()
    db = out / "database.json"
    serialized = json.dumps(database(session, author_reference=a.author_reference))
    if out.exists() and a.resume_interrupted:
        if (
            set(p.name for p in out.iterdir()) - {"database.json", "pipeline.log"}
            or db.read_text() != serialized
        ):
            raise ValueError(
                f"Refusing to overwrite existing results or a different session: {out}"
            )
    else:
        out.mkdir(parents=True, exist_ok=False)
        db.write_text(serialized)
    # Single-worker fallback in dlp_mpi 0.0.4 requires a numeric worker count.
    os.environ.setdefault("SLURM_STEP_NUM_TASKS", "1")
    sys.argv = [
        "interspeech_25_final.py",
        "with",
        "libri",
        'dsets=["libricss"]',
        "noctua1=False",
        "noctua2=False",
        f"json_path={db}",
        f"experiment_dir={out}",
    ]
    start = time.perf_counter()
    try:
        runpy.run_module(
            "spatiospectral_diarization.interspeech_25_final", run_name="__main__"
        )
    except SystemExit as exc:
        if exc.code not in (0, None):
            raise
    files = sorted(out.glob("*.rttm"))
    if len(files) != 4:
        raise RuntimeError(f"Expected the four author RTTMs, found {files}")
    receipt = {
        "session": a.session,
        "split": session["split"],
        "reference_provided_to_evaluator": a.author_reference,
        "channels": [1, 3, 4, 6],
        "seconds": time.perf_counter() - start,
        "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "database_sha256": digest(db),
        "audio_sha256": digest(session["recordings"][0]["audio_paths"][0]),
        "rttm_sha256": {p.name: digest(p) for p in files},
    }
    temporary = out / "receipt.partial"
    temporary.write_text(json.dumps(receipt, indent=2))
    temporary.replace(out / "receipt.json")


if __name__ == "__main__":
    main()
