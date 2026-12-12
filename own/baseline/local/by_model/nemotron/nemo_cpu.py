"""Replay verified Table 1 inputs with official NeMo inference and scoring on CPU."""

import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory

BASE = Path(__file__).resolve().parents[3]
HERE = BASE / "audit/priority-20261210"
ASSETS = (BASE / ".artifacts").resolve()
sys.path.insert(0, str(BASE / "local/research_baseline/inference"))
from run import LATENCIES  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from nemo_inputs import CONDITIONS  # noqa: E402
from nemo_table1 import LATENCIES as PAPER_LATENCIES, TARGETS  # noqa: E402


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ami_inputs(latency, session):
    manifest = ASSETS / f"outputs/nemo-official-cu13-sdm-{latency}/audio.jsonl"
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    corpus = json.loads((ASSETS / "data/ami/manifest.json").read_bytes())
    expected = {r["session"]: r for r in corpus if r["channel"] == "sdm"}
    assert len(rows) == len(expected) == 16
    assert {Path(r["audio_filepath"]).stem for r in rows} == set(expected)
    if session:
        if session not in expected:
            raise ValueError(f"Unknown AMI test session {session}")
        rows = [r for r in rows if Path(r["audio_filepath"]).stem == session]
    inputs = {}
    for row in rows:
        wav = Path(row["audio_filepath"])
        item = expected[wav.stem]
        ref = ASSETS / "src/forced/AMI/test" / (wav.stem + ".rttm")
        assert wav.samefile(ASSETS / "data/ami" / item["file"]) and ref.samefile(row["rttm_filepath"])
        assert row["offset"] == 0 and row["duration"] == item["frames"] / 16000
        inputs[wav.stem] = dict(audio_sha256=digest(wav), reference_sha256=digest(ref))
    return manifest, rows, inputs


def dihard_inputs(latency):
    manifest = ASSETS / f"outputs/nemo-dihard3-sample-{latency}/audio.jsonl"
    (row,) = map(json.loads, manifest.read_text().splitlines())
    catalog = json.loads((BASE / "evidence/inputs/dihard-public-recording.json").read_bytes())
    uid = catalog["recording"]
    wave, ref = Path(row["audio_filepath"]), Path(row["rttm_filepath"])
    assert wave.stem == uid and digest(wave) == catalog["catalog_audio_sha256"]
    assert digest(ref) == catalog["catalog_rttm_sha256"] and row["duration"] == catalog["seconds"]
    assert row["offset"] == 0 and not row.get("uem_filepath")
    return manifest, [row], {uid: dict(audio_sha256=digest(wave), reference_sha256=digest(ref))}


def public_inputs(manifest):
    condition = manifest.parent.name
    dataset = next((k for k, v in CONDITIONS.items() if v == condition), None)
    if dataset is None:
        raise ValueError("Expected a per-condition audio.jsonl from nemo_inputs.py --export")
    receipt = json.loads((HERE / "nemotron-inputs.json").read_bytes())[condition]
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    trials = {}
    inputs = {}
    for r in rows:
        wav, ref = Path(r["audio_filepath"]), Path(r["rttm_filepath"])
        frames = round(r["duration"] * 16000)
        if not wav.is_absolute() or not ref.is_absolute():
            raise ValueError("NeMo needs absolute audio and reference paths in this manifest")
        if r["duration"] != frames / 16000 or r["offset"] != 0 or r.get("uem_filepath"):
            raise ValueError(f"Expected the full recording for {wav.stem}")
        audio_sha = digest(wav)
        ref_sha = digest(ref)
        trials[wav.stem] = [audio_sha, ref_sha, frames]
        inputs[wav.stem] = dict(audio_sha256=audio_sha, reference_sha256=ref_sha)
    signature = hashlib.sha256(json.dumps(trials, sort_keys=True).encode()).hexdigest()
    if (
        signature != receipt["trials_sha256"]
        or len(rows) != len(trials)
        or len(trials) != receipt["trials"]
    ):
        raise ValueError(f"Trial IDs, waveform bytes, references or durations differ for {condition}")
    return dataset, rows, inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--latency", choices=("30.4", "1.04", "0.32"), default="30.4")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--dihard-sample", action="store_true", help="run the single public LDC catalog recording"
    )
    group.add_argument("--session", help="evaluate just this full AMI meeting")
    group.add_argument(
        "--public-manifest",
        type=Path,
        help="complete per-condition audio.jsonl from nemo_inputs.py --export",
    )
    args = parser.parse_args()
    root = BASE / "models/nemotron"
    script = root / "source/examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py"
    weight = root / "checkpoints/release/Nemotron-3-Diarization.nemo"
    if args.dihard_sample:
        manifest, rows, inputs = dihard_inputs(args.latency)
        dataset = "DIHARD III public LDC sample"
    elif args.public_manifest:
        manifest = args.public_manifest.resolve()
        dataset, rows, inputs = public_inputs(manifest)
    else:
        manifest, rows, inputs = ami_inputs(args.latency, args.session)
        dataset = "AMI Test SDM"
    checkpoint = digest(weight)
    assert checkpoint == "867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d"
    chunk, right, fifo, update = LATENCIES[args.latency]
    settings = [
        "batch_size=1",
        "precision=32",
        "collar=0",
        "ignore_overlap=false",
        "compile_encoder=false",
        "spkcache_len=264",
        f"chunk_len={chunk}",
        f"chunk_right_context={right}",
        f"fifo_len={fifo}",
        f"spkcache_update_period={update}",
        "chunk_left_context=0",
        "max_batch_dur=3000",
        "num_workers=0",
    ]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="3",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="3",
        HF_HUB_OFFLINE="1",
        WANDB_MODE="disabled",
    )
    with TemporaryDirectory(prefix=manifest.parent.name + "-") as tmp:
        out = Path(tmp)
        env.setdefault("NUMBA_CACHE_DIR", str(out / "numba"))
        env.setdefault("MPLCONFIGDIR", str(out / "matplotlib"))
        run_manifest = out / "audio.jsonl"
        if args.session:
            run_manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
        else:
            run_manifest.symlink_to(manifest)
        cmd = [
            sys.executable,
            str(script),
            f"model_path={weight}",
            f"dataset_manifest={run_manifest}",
            f"out_rttm_dir={out}/rttm",
            *settings,
        ]
        subprocess.run(cmd, env=env, cwd=out, check=True)
        subprocess.run(
            [sys.executable, BASE / "local/recipes/nemo_score.py", out], env=env, cwd=out, check=True
        )
        hyps = {p.stem: p.read_text() for p in (out / "rttm").glob("*.rttm")}
        assert set(hyps) == set(inputs)
        scores = json.loads((out / "score.json").read_bytes())
        paper = (
            None
            if (args.session or args.dihard_sample)
            else TARGETS[dataset][PAPER_LATENCIES.index(args.latency)]
        )
        record = dict(
            dataset=dataset,
            latency_seconds=float(args.latency),
            session=next(iter(inputs)) if args.dihard_sample else args.session,
            backend="CPU FP32, batch size 1",
            python=platform.python_version(),
            versions={
                name: version(name)
                for name in ("torch", "nemo_toolkit", "lhotse", "numpy", "hydra-core")
            },
            settings=settings,
            inputs=inputs,
            checkpoint_sha256=checkpoint,
            source_revision=subprocess.check_output(
                ["git", "-C", root / "source", "rev-parse", "HEAD"], text=True
            ).strip(),
            manifest_sha256=digest(run_manifest),
            scores=scores,
            paper_DER_percent=paper,
            delta_DER_pp=scores["DER_percent"] - paper if paper is not None else None,
            hypothesis_rttm=hyps,
        )
        suffix = "" if args.latency == "30.4" and not args.session else f"-{args.latency}"
        if args.session:
            suffix += "-" + args.session
        path = HERE / f"nemotron-ami-sdm-cpu{suffix}.json"
        if args.public_manifest:
            path = HERE / f"nemotron-{manifest.parent.name}-cpu-{args.latency}.json"
        if args.dihard_sample:
            path = HERE / f"nemotron-dihard-sample-cpu-{args.latency}.json"
            prior = json.loads((manifest.parent / "score.json").read_bytes())
            record.update(
                archive_GPU_DER_percent=prior["DER_percent"],
                evaluation_region="Full 49.3191875-second catalog recording. Original UEM unavailable.",
                full_eval_recordings=259,
            )
        tmpout = path.with_suffix(".pending")
        tmpout.write_text(json.dumps(record, indent=2) + "\n")
        tmpout.replace(path)


if __name__ == "__main__":
    main()
