"""Validate a licensed NeMo test manifest and run a full paper latency with its scoring regions."""

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(BASE / "local/research_baseline/inference"))
from run import LATENCIES  # noqa: E402


def load_rttm(path):
    speakers = defaultdict(lambda: defaultdict(list))
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith(("#", ";;")):
            continue
        fields = line.split()
        if fields[0] != "SPEAKER":
            continue
        speakers[fields[1]][fields[7]].append((float(fields[3]), float(fields[4])))
    return {uid: sorted(sorted(v) for v in times.values()) for uid, times in speakers.items()}


def callhome_refs():
    path = BASE / "evidence/inputs/callhome/part2.rttm"
    expected_hash = json.loads((path.parent / "origin.json").read_bytes())["part2_rttm_sha256"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash
    refs = load_rttm(path)
    assert len(refs) == 250
    return refs


def regions(row, uid):
    start = row["offset"]
    end = start + row["duration"]
    if not row.get("uem_filepath"):
        return [[start, end]]
    intervals = []
    for line in Path(row["uem_filepath"]).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith(("#", ";;")):
            continue
        session, _, left, right = line.split()
        if session == uid:
            a, b = max(start, float(left)), min(end, float(right))
            if b > a:
                intervals.append([a, b])
    if not intervals:
        raise ValueError(f"No scoring region inside the manifest for {uid}")
    return sorted(intervals)


def inspect(source, dataset):
    import soundfile as sf

    if dataset == "dihard3":
        catalog = json.loads((BASE / "evidence/inputs/dihard-public-recording.json").read_bytes())
        expected = set(catalog["published_eval_roster"])
        original = BASE / ".artifacts/data/dihard-catalog/desc/addenda/LDC2022S14.rttm"
        assert hashlib.sha256(original.read_bytes()).hexdigest() == catalog["catalog_rttm_sha256"]
    else:
        refs = callhome_refs()
        expected = set(refs)
    if dataset == "dihard3" and source.is_dir():
        # The public pyannote .test.rttm contains predictions. Use LDC's original labels.
        assert len(expected) == 259
        data = source.resolve() / "data"
        available = {p.stem for p in (data / "flac").glob("*.flac")}
        if available != expected:
            raise ValueError(
                f"dihard3: {len(available & expected)}/259 expected recordings and "
                f"{len(available - expected)} unexpected recordings in {data / 'flac'}"
            )
        rows = [
            dict(
                audio_filepath=str(data / "flac" / (uid + ".flac")),
                rttm_filepath=str(data / "rttm" / (uid + ".rttm")),
                uem_filepath=str(data / "uem" / (uid + ".uem")),
                label="infer",
                text="-",
            )
            for uid in sorted(expected)
        ]
    else:
        rows = [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    session_rows = {}
    for row in rows:
        for key in ("audio_filepath", "rttm_filepath", "uem_filepath"):
            if row.get(key):
                # Keep the recording alias basename even when its physical target is named differently.
                row[key] = str((source.parent / row[key]).absolute())
        audio = Path(row["audio_filepath"])
        uid = audio.stem
        if uid in session_rows or uid not in expected:
            raise ValueError(f"Duplicate or out-of-split recording: {uid}")
        info = sf.info(audio)
        start = row.get("offset") or 0
        dur = info.duration if row.get("duration") is None else row["duration"]
        if info.channels != 1 or start != 0 or not math.isclose(dur, info.duration, rel_tol=0, abs_tol=0.001):
            raise ValueError(f"Expected the full mono recording; supply scoring regions in a UEM: {uid}")
        if not info.frames:
            raise ValueError(f"Empty audio: {uid}")
        row.update(offset=0, duration=dur)
        labels = load_rttm(Path(row["rttm_filepath"]))
        if set(labels) != {uid} or (dataset == "callhome2" and labels[uid] != refs[uid]):
            raise ValueError(f"Reference does not match the expected recording or labels: {uid}")
        if dataset == "dihard3" and uid == catalog["recording"] and labels != load_rttm(original):
            raise ValueError("DIHARD reference for the catalog sample differs from LDC's labels.")
        regions(row, uid)
        session_rows[uid] = row
    missing = expected - session_rows.keys()
    if missing:
        raise ValueError(
            f"{dataset}: {len(session_rows)}/{len(expected)} complete; missing {sorted(missing)[:4]} ..."
        )
    return session_rows


def rescore(rows, folder, collar, groups=()):
    from nemo.collections.asr.metrics.der import (
        _count_speakers_in_manifest_region,
        score_labels,
    )
    from nemo.collections.asr.parts.utils.speaker_utils import (
        get_uem_object,
        labels_to_supervisions,
        rttm_to_labels,
    )

    refs, hyps, uems = [], [], []
    for uid, row in rows.items():
        ext = row["offset"] + row["duration"]
        refs.append(
            [uid, labels_to_supervisions(rttm_to_labels(row["rttm_filepath"]), uid)]
        )
        hyp = folder / (uid + ".rttm")
        hyps.append(
            [uid, labels_to_supervisions(rttm_to_labels(str(hyp)), uid, audio_end=ext)]
        )
        uems.append(get_uem_object(regions(row, uid), uid))
    counts = [
        (
            _count_speakers_in_manifest_region(ref, rows[uid]),
            _count_speakers_in_manifest_region(hyp, rows[uid]),
        )
        for (uid, ref), (_, hyp) in zip(refs, hyps, strict=True)
    ]
    differences = [abs(a - b) for a, b in counts]
    additional = dict(
        SCA_percent=100 * differences.count(0) / len(counts),
        speaker_count_MAE=sum(differences) / len(counts),
    )
    for low, high in groups:
        selected = [i for i, (n, _) in enumerate(counts) if low <= n <= high]
        if not selected:
            raise ValueError(f"Empty registered reference speaker group {low}..{high}")
        subset = {refs[i][0]: rows[refs[i][0]] for i in selected}
        _, _, (sub_der, _, _, _) = score_labels(
            subset,
            *([items[i] for i in selected] for items in (refs, hyps, uems)),
            collar=collar,
            ignore_overlap=False,
            verbose=False,
        )
        label = str(low) if low == high else f"{low}_{high}"
        additional[f"DER_{label}_spk_percent"] = 100 * sub_der
    _, _, (der, conf, fa, miss) = score_labels(
        rows, refs, hyps, uems, collar=collar, ignore_overlap=False, verbose=False
    )
    return dict(
        **additional,
        DER_percent=100 * der,
        confusion_percent=100 * conf,
        false_alarm_percent=100 * fa,
        miss_percent=100 * miss,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=("dihard3", "callhome2"))
    p.add_argument(
        "source",
        type=Path,
        help="LDC2022S14 release root for DIHARD, or CALLHOME JSONL with mono audio, per-recording RTTM and optional UEM",
    )
    p.add_argument("--latency", choices=LATENCIES, default="30.4")
    p.add_argument("--output", type=Path, help="new output directory; omit to validate only")
    p.add_argument(
        "--checkout",
        type=Path,
        default=BASE / "models/nemotron/source",
        help="NeMo Git checkout to import and execute",
    )
    args = p.parse_args()
    rows = inspect(args.source, args.dataset)
    print(f"Validated {len(rows)} {args.dataset} recordings")
    if args.output is None:
        return
    import torch

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("The model-card BF16 GPU run needs a CUDA device with BF16 support.")
    subprocess.run(
        [sys.executable, BASE / "local/prepare_models.py", "--check", "nemotron"],
        check=True,
    )
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    manifest = out / "audio.jsonl"
    manifest.write_text("".join(json.dumps(r) + "\n" for r in rows.values()))
    inputs = {}
    for uid, row in rows.items():
        inputs[uid] = {}
        for field in ("audio_filepath", "rttm_filepath", "uem_filepath"):
            if row.get(field):
                with open(row[field], "rb") as stream:
                    inputs[uid][field] = hashlib.file_digest(stream, "sha256").hexdigest()
    (out / "inputs.sha256.json").write_text(json.dumps(inputs, indent=2) + "\n")
    collar = 0.25 if args.dataset == "callhome2" else 0.0
    chunk, right, fifo, update = LATENCIES[args.latency]
    model = BASE / "models/nemotron"
    checkout = args.checkout.resolve()
    revision = subprocess.check_output(["git", "-C", checkout, "rev-parse", "HEAD"], text=True).strip()
    env = dict(os.environ)
    runtime_paths = [str(checkout)]
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from nemo_revision_deps import PROFILES

    if revision in PROFILES:
        runtime_paths.append(str(BASE / ".artifacts/tools" / PROFILES[revision][0]))
    env["PYTHONPATH"] = os.pathsep.join(runtime_paths)
    script = checkout / "examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py"
    cmd = [
        sys.executable,
        str(script),
        f"model_path={model}/checkpoints/release/Nemotron-3-Diarization.nemo",
        f"dataset_manifest={manifest}",
        "batch_size=32",
        "precision=bf16",
        f"collar={collar}",
        "ignore_overlap=false",
        "compile_encoder=false",
        "max_batch_dur=3000",
        "chunk_left_context=0",
        "spkcache_len=264",
        f"chunk_len={chunk}",
        f"chunk_right_context={right}",
        f"fifo_len={fifo}",
        f"spkcache_update_period={update}",
        f"out_rttm_dir={out}/rttm",
    ]
    (out / "command.json").write_text(json.dumps(cmd, indent=2) + "\n")
    subprocess.run(cmd, cwd=out, env=env, check=True)
    groups = (
        [(1, 4), (5, 9)] if args.dataset == "dihard3" else [(n, n) for n in range(2, 7)]
    )
    sys.path[:0] = runtime_paths
    scores = rescore(rows, out / "rttm", collar, groups)
    from nemo_registered_metrics import compare, conditions

    dataset_label = "DIHARD III" if args.dataset == "dihard3" else "CALLHOME-Part2"
    cell, = [r for r in conditions() if r["dataset"] == dataset_label and r["condition"] == args.latency + " s"]
    result = dict(
        registered_metrics=compare(cell, scores, str(out)),
        dataset=args.dataset,
        recordings=len(rows),
        collar=collar,
        ignore_overlap=False,
        latency=args.latency,
        explicit_uem_recordings=sum(bool(r.get("uem_filepath")) for r in rows.values()),
        manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
        input_hashes_sha256=hashlib.sha256((out / "inputs.sha256.json").read_bytes()).hexdigest(),
        source_revision=revision,
        **scores,
    )
    (out / "score.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
