"""Run the upstream BF16 evaluation on a verified set of local Table 1 recordings."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from nemo_revision_deps import PROFILES
from nemo_inputs import (
    ASSETS,
    BASE,
    CONDITIONS,
    expected_inputs,
    hash_file,
    resolve_audio,
)
from nemo_table1 import LATENCIES as PAPER_LATENCIES, TARGETS, measure

sys.path.insert(0, str(BASE / "local/research_baseline/inference"))
from run import LATENCIES


def inputs(condition, previous_mix=False):
    headset = condition in ("ali-near", "nsf-mhm")
    if previous_mix and not headset:
        raise ValueError("--previous-mix requires a headset condition")
    if headset and not previous_mix:
        folder = ASSETS / "data/ivan-sox-20261212" / condition
        mixes = json.loads((folder / "mixes.json").read_bytes())["recordings"]
        checks = {Path(m["output"]).resolve(): m["sha256"] for m in mixes.values()}
    elif condition == "dihard-sample":
        folder = ASSETS / "outputs/nemo-dihard3-sample-30.4"
        catalog = json.loads(
            (BASE / "evidence/inputs/dihard-public-recording.json").read_bytes()
        )
    elif previous_mix and condition == "nsf-mhm":
        folder = ASSETS / "outputs/nemo-nsf-mhm-30.4"
    else:
        folder = ASSETS / ("outputs/nemo-official-cu13-" + condition + "-30.4")
    rows = list(map(json.loads, (folder / "audio.jsonl").read_bytes().splitlines()))
    expected = {} if condition == "dihard-sample" else expected_inputs(condition)
    ids = []
    for row in rows:
        wav = Path(row["audio_filepath"])
        uid = wav.stem
        ids.append(uid)
        actual = hash_file(resolve_audio(wav))
        if condition == "dihard-sample":
            assert (
                uid == catalog["recording"]
                and actual == catalog["catalog_audio_sha256"]
            )
            assert (
                hash_file(Path(row["rttm_filepath"])) == catalog["catalog_rttm_sha256"]
            )
        else:
            old_hash, reference, frames = expected[uid]
            required = (
                checks[wav.resolve()] if headset and not previous_mix else old_hash
            )
            assert actual == required and reference.samefile(row["rttm_filepath"])
            assert row["offset"] == 0 and frames == round(row["duration"] * 16000)
        if not wav.is_file():
            raise FileNotFoundError(wav)
    assert len(set(ids)) == len(rows)
    assert set(ids) == (set(expected) if expected else {catalog["recording"]})
    return rows


def supplied_headsets(code, directory):
    """Bind an externally prepared 16 kHz mono roster to the frozen reference timeline."""
    import soundfile as sf

    if code not in ("ali-near", "nsf-mhm"):
        raise ValueError("Prepared inputs apply to the headset conditions")
    expected = expected_inputs(code)
    files = {wav.stem: wav.resolve() for wav in directory.glob("*.wav")}
    missing = expected.keys() - files.keys()
    if missing:
        raise ValueError(f"Missing prepared headsets: {sorted(missing)}")
    rows, hashes = [], {}
    for uid, (_, reference, frames) in expected.items():
        wav = files[uid]
        info = sf.info(wav)
        if (info.samplerate, info.channels, info.frames) != (16000, 1, frames):
            raise ValueError(f"Prepared waveform or time extent differs for {uid}: {info}")
        rows.append(dict(audio_filepath=str(directory.resolve() / (uid + ".wav")), rttm_filepath=str(reference),
                         offset=0, duration=frames / 16000, label="infer", text="-"))
        hashes[uid] = dict(sha256=hash_file(wav), subtype=info.subtype)
    return rows, {"recordings": hashes, "unused_wav_ids": sorted(files.keys() - expected.keys())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("revision")
    p.add_argument("condition", choices=[*CONDITIONS.values(), "dihard-sample"])
    p.add_argument("latency", choices=LATENCIES)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--max-batch-dur", type=int, choices=(3000, 36000), default=3000)
    mix=p.add_mutually_exclusive_group()
    mix.add_argument("--prepared-headsets", type=Path, help="Directory of verified author-prepared UID.wav files")
    mix.add_argument(
        "--previous-mix",
        action="store_true",
        help="use the original local PCM24 headset mix",
    )
    args = p.parse_args()
    checkout = args.checkout.resolve()
    if (checkout / ".git").exists():
        head = subprocess.check_output(
            ["git", "-C", checkout, "rev-parse", "HEAD"], text=True
        ).strip()
        assert head == args.revision
        subprocess.run(
            [
                "git",
                "-C",
                checkout,
                "diff",
                "--quiet",
                "HEAD",
                "--",
                "nemo",
                "examples",
            ],
            check=True,
        )
    elif checkout.name != "Speech-" + args.revision:
        raise ValueError(
            "Expected a commit-addressed upstream archive or a verified Git checkout"
        )
    out = (
        args.root.resolve() / args.revision[:7] / (args.condition + "-" + args.latency)
    )
    if args.prepared_headsets:
        rows, hashes = supplied_headsets(args.condition,args.prepared_headsets)
        out.mkdir(exist_ok=False,parents=True)
        (out/"prepared-inputs.json").write_text(json.dumps(hashes,indent=2)+"\n")
    else:
        out.mkdir(exist_ok=True, parents=True)
        rows = inputs(args.condition, args.previous_mix)
    manifest = out / "audio.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows))
    weight = ASSETS / "models/nemotron/Nemotron-3-Diarization.nemo"
    assert (
        hash_file(weight)
        == "867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d"
    )
    chunk, right, fifo, update = LATENCIES[args.latency]
    script = (
        checkout
        / "examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py"
    )
    cmd = [
        sys.executable,
        str(script),
        f"model_path={weight}",
        f"dataset_manifest={manifest}",
        "batch_size=32",
        "collar=0",
        "ignore_overlap=false",
        "precision=bf16",
        "compile_encoder=false",
        f"max_batch_dur={args.max_batch_dur}",
        "chunk_left_context=0",
        "spkcache_len=264",
        f"chunk_len={chunk}",
        f"chunk_right_context={right}",
        f"fifo_len={fifo}",
        f"spkcache_update_period={update}",
        f"out_rttm_dir={out}/rttm",
    ]
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            map(str, (checkout, ASSETS / "tools" / PROFILES[args.revision][0]))
        ),
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        WANDB_MODE="disabled",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
    )
    probe = (
        "import nemo, torch, json; from nemo.collections.asr.models import SortformerEncLabelModel as M; "
        "import inspect; print(json.dumps([nemo.__file__,inspect.getfile(M),torch.__version__,"
        "torch.cuda.get_device_name(),torch.cuda.is_bf16_supported()]))"
    )
    info = json.loads(
        subprocess.check_output(
            [sys.executable, "-c", probe], env=env, cwd=out, text=True
        ).splitlines()[-1]
    )
    assert all(Path(f).is_relative_to(checkout) for f in info[:2]) and info[-1]
    (out / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    with (out / "inference.log").open("w") as log:
        subprocess.run(
            cmd, cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True
        )
    summary, sessions, _ = measure(out, len(rows))
    paper = None
    if args.condition != "dihard-sample" and args.latency in PAPER_LATENCIES:
        name = next(k for k, v in CONDITIONS.items() if v == args.condition)
        paper = TARGETS[name][PAPER_LATENCIES.index(args.latency)]
    summary.update(
        revision=args.revision,
        runtime=info,
        condition=args.condition,
        latency=args.latency,
        paper_der=paper,
        signed_difference_pp=summary["DER"] - paper if paper is not None else None,
        checkpoint_sha256=hash_file(weight),
        session_error_and_speaker_microseconds=sessions,
    )
    (out / "score.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(args.condition, args.latency, summary["DER"], flush=True)


if __name__ == "__main__":
    main()
