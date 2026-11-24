"""Verify SMS-WSJ test_eval92, run five fixed ArrayDPS trials and score row 2a."""

import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf
from scipy.optimize import linear_sum_assignment
from evaluation.io import digest
from evaluation.metrics import si_sdr

SPLIT = "test_eval92"
SIZE = 1332
SEED = 2026
EMA = "34e10fb3f9e3ac08a15e996a260c8def03063f9f822b8536fe3eebee5af54d24"


def inventory(database):
    records = json.loads(database.read_text())["datasets"][SPLIT]
    if len(records) != SIZE:
        raise ValueError(f"{SPLIT} requires all {SIZE} mixtures, got {len(records)}")
    rooms = set()
    for sid, row in records.items():
        parts = sid.split("_")
        if len(parts) != 3 or not parts[0].isdecimal() or sid != row["example_id"]:
            raise ValueError(f"Invalid official mixture identifier {sid}")
        rooms.add(int(parts[0]))
        if row["num_speakers"] != 2 or len(set(row["speaker_id"])) != 2:
            raise ValueError(f"Expected two speakers in {sid}")
    if rooms != set(range(SIZE)):
        raise ValueError("Incomplete room index in source database")
    return records


def prepare(database, root, output):
    records = inventory(database)
    observations = {p.stem for p in (root / "observation" / SPLIT).glob("*.wav")}
    if observations != set(records):
        raise ValueError(
            f"Mismatch against database: missing {len(set(records) - observations)}, unexpected {len(observations - set(records))}"
        )
    manifest, refs = [], {}
    for sid, row in sorted(records.items()):
        audio = (root / "observation" / SPLIT / (sid + ".wav")).resolve(strict=True)
        n = row["num_samples"]["observation"]
        if row["audio_path"]["observation"].split("/")[-1] != audio.name:
            raise ValueError(f"Metadata/waveform disagreement in {sid}")
        files = [audio] + [
            (root / kind / SPLIT / f"{sid}_{i}.wav").resolve(strict=True)
            for kind in ("early", "tail")
            for i in (0, 1)
        ]
        for f in files:
            info = sf.info(f)
            if (info.frames, info.samplerate, info.channels) != (n, 8000, 6):
                raise ValueError(f"Expected aligned six-channel 8 kHz images in {f}")
        manifest.append(
            dict(
                dataset="sms_wsj",
                split="test",
                session=sid,
                frames=n,
                recordings=[
                    dict(recording=sid, audio_paths=[str(audio)], sha256=digest(audio))
                ],
            )
        )
        refs[sid] = [dict(path=str(f), sha256=digest(f)) for f in files[1:]]
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "registered"
        stage.mkdir()
        (stage / "inputs.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in manifest)
        )
        (stage / "targets.json").write_text(json.dumps(refs))
        (stage / "protocol.json").write_text(
            json.dumps(
                dict(
                    split=SPLIT,
                    mixtures=SIZE,
                    database_sha256=digest(database),
                    inputs_sha256=digest(stage / "inputs.jsonl"),
                    targets_sha256=digest(stage / "targets.json"),
                    channels=[0, 2, 4],
                    reference_channel=0,
                    targets="first-mic early plus tail, one per source",
                    source_count="two, oracle from task design",
                    seeds=list(range(SEED, SEED + 5)),
                    generation="five fixed trials, no reference-dependent stopping",
                    recipe="official_code",
                    original_paper_sampler_equivalence=False,
                ),
                indent=2,
            )
        )
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)


def registered(root):
    proto = json.loads((root / "protocol.json").read_text())
    if proto["inputs_sha256"] != digest(root / "inputs.jsonl"):
        raise ValueError("Modified inference manifest")
    rows = [json.loads(s) for s in (root / "inputs.jsonl").read_text().splitlines()]
    if len(rows) != SIZE or len({r["session"] for r in rows}) != SIZE:
        raise ValueError("Incomplete inference manifest")
    return rows


def verify_run(dest, row):
    run = json.loads((dest / "run.json").read_text())
    sid = row["session"]
    if (
        run["session"],
        run["dataset"],
        run["recipe"],
        run["checkpoint_sha256"],
        run["channels"],
        run["steps"],
        run["num_sources"],
        run["source_count_provenance"],
        run["duration"],
    ) != (
        sid,
        "sms_wsj",
        "official_code",
        EMA,
        [0, 2, 4],
        400,
        2,
        "oracle",
        row["frames"] / 8000,
    ):
        raise ValueError(f"Wrong trial protocol for {sid}")
    if [r["seed"] for r in run["measurements"]] != list(range(SEED, SEED + 5)):
        raise ValueError(f"Incorrect fixed trials in {sid}")
    if run.get("input_sha256") != row["recordings"][0]["sha256"]:
        raise ValueError(f"Different source in {sid}")
    for trial in range(5):
        for speaker in range(2):
            wav = dest / f"trial{trial}_reference_s{speaker}.wav"
            if digest(wav) != run["image_sha256"][wav.name]:
                raise ValueError(f"Changed separation image: {wav}")


def infer(root, output, python, weights):
    rows = registered(root)
    if digest(weights) != EMA:
        raise ValueError("Wrong release EMA checkpoint")
    output.mkdir(parents=True, exist_ok=True)
    for row in rows:
        sid, rec = row["session"], row["recordings"][0]
        dest = output / sid
        if dest.exists():
            verify_run(dest, row)
            continue
        if digest(rec["audio_paths"][0]) != rec["sha256"]:
            raise ValueError(f"Changed observation: {sid}")
        with tempfile.TemporaryDirectory(dir=output) as tmp:
            stage = Path(tmp) / "trials"
            subprocess.run(
                [
                    str(python),
                    "-m",
                    "baselines.arraydps.run",
                    "--manifest",
                    str(root / "inputs.jsonl"),
                    "--dataset",
                    "sms_wsj",
                    "--session",
                    sid,
                    "--recording",
                    sid,
                    "--start",
                    "0",
                    "--duration",
                    str(row["frames"] / 8000),
                    "--channels",
                    "0",
                    "2",
                    "4",
                    "--speakers",
                    "2",
                    "--speaker-count-source",
                    "oracle",
                    "--steps",
                    "400",
                    "--trials",
                    "5",
                    "--checkpoint",
                    str(weights),
                    "--seed",
                    str(SEED),
                    "--output",
                    str(stage),
                ],
                check=True,
            )
            run = json.loads((stage / "run.json").read_text())
            run.update(
                input_sha256=rec["sha256"],
                image_sha256={
                    p.name: digest(p) for p in stage.glob("trial*_reference_s*.wav")
                },
            )
            (stage / "run.json").write_text(json.dumps(run, indent=2))
            verify_run(stage, row)
            stage.rename(dest)


def measures(reference, estimate):
    from fast_bss_eval import sdr
    from pesq import pesq
    from pystoi import stoi

    matrix = np.array([[si_sdr(r, e) for e in estimate] for r in reference])
    ri, ei = linear_sum_assignment(-matrix)
    pairs = list(zip(ri, ei))
    return dict(
        si_sdr_db=float(matrix[ri, ei].mean()),
        sdr_db=float(
            sdr(reference, estimate, filter_length=512, zero_mean=False).mean()
        ),
        pesq_nb=float(
            np.mean([pesq(8000, reference[i], estimate[j], "nb") for i, j in pairs])
        ),
        estoi=float(
            np.mean(
                [stoi(reference[i], estimate[j], 8000, extended=True) for i, j in pairs]
            )
        ),
    )


def score(root, predictions, output):
    rows = registered(root)
    if (
        digest(root / "targets.json")
        != json.loads((root / "protocol.json").read_text())["targets_sha256"]
    ):
        raise ValueError("Modified target manifest")
    targets = json.loads((root / "targets.json").read_text())
    if set(targets) != {r["session"] for r in rows}:
        raise ValueError("Incomplete source image manifest")
    scenes = {}
    for row in rows:
        sid = row["session"]
        dest = predictions / sid
        verify_run(dest, row)
        images = []
        for f in targets[sid]:
            if digest(f["path"]) != f["sha256"]:
                raise ValueError(f"Changed gold image: {sid}")
            images.append(sf.read(f["path"], always_2d=True)[0][:, 0])
        reference = np.stack([images[0] + images[2], images[1] + images[3]])
        trials = []
        for t in range(5):
            estimate = np.stack(
                [sf.read(dest / f"trial{t}_reference_s{i}.wav")[0] for i in (0, 1)]
            )
            trials.append(measures(reference, estimate))
        scenes[sid] = trials
    summary = {}
    for key in next(iter(scenes.values()))[0]:
        values = np.array([[t[key] for t in trials] for trials in scenes.values()])
        summary[key] = dict(
            mean=float(values.mean()),
            mean_within_scene_sd_ddof0=float(values.std(axis=1).mean()),
            mean_within_scene_sd_ddof1=float(values.std(axis=1, ddof=1).mean()),
        )
    with output.open("x") as f:
        json.dump(
            dict(
                complete=True,
                scope="entire SMS-WSJ split on released sampler",
                metrics=summary,
                mixtures=SIZE,
                trials_per_mixture=5,
                protocol_sha256=digest(root / "protocol.json"),
                perceptual_assignment="SI-SDR optimum",
                sdr_assignment="512-tap SDR optimum",
                author_metric_library_and_ddof_unconfirmed=True,
                scenes=scenes,
            ),
            f,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True, dest="action")
    for name, args in (
        ("prepare", ("database", "root", "output")),
        ("infer", ("root", "output", "python", "weights")),
        ("score", ("root", "predictions", "output")),
    ):
        cmd = commands.add_parser(name)
        for arg in args:
            cmd.add_argument(arg, type=Path)
    a = parser.parse_args()
    if a.action == "prepare":
        prepare(a.database, a.root, a.output)
    elif a.action == "infer":
        infer(a.root, a.output, a.python, a.weights)
    else:
        score(a.root, a.predictions, a.output)


if __name__ == "__main__":
    main()
