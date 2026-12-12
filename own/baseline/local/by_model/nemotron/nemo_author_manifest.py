"""Bind the author's two evaluation lists to local paths without changing trial order or duration."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import soundfile as sf

from nemo_licensed import BASE, callhome_refs, load_rttm

NAMES = {"callhome2": "callhome_part2_eval.json", "dihard3": "dihard3_eval.json"}
SUMS = {
    "callhome2": "9b99497eaf01d98bc4d3f8b1678379a971bf6ffd8603142feb7723e8a38f480d",
    "dihard3": "6109fe3438f44257164446dd463e303ef8a417df98110e0b558763fed2c9e48a",
}


def bind(dataset, manifest, root, output):
    raw = manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SUMS[dataset]:
        raise ValueError(f"Unexpected bytes for {manifest}")
    rows = list(map(json.loads, raw.splitlines()))
    ids = [Path(r["audio_filepath"]).stem for r in rows]
    catalog = json.loads(
        (BASE / "evidence/inputs/dihard-public-recording.json").read_bytes()
    )
    refs = callhome_refs() if dataset == "callhome2" else {}
    expected = refs.keys() if refs else catalog["published_eval_roster"]
    if set(ids) != set(expected) or len(ids) != len(set(ids)):
        raise ValueError("Author IDs differ from the local roster")
    output.mkdir(parents=True, exist_ok=True)
    pub = BASE / ".artifacts/data/dihard-catalog/desc/addenda"
    refdir = output / "reference"
    disc_audio = defaultdict(list)
    if refs:
        for path in root.rglob("*.sph"):
            if path.stem in expected:
                disc_audio[path.stem].append(path)
        refdir.mkdir(exist_ok=True)
        lines = defaultdict(list)
        for line in (
            (BASE / "evidence/inputs/callhome/part2.rttm").read_text().splitlines()
        ):
            lines[line.split()[1]].append(line)
    resolved = []
    missing_audio, missing_rttm, exceeds = [], [], {}
    for uid, row in zip(ids, rows, strict=True):
        assert (
            row["offset"] == 0
            and row["duration"] > 0
            and Path(row["rttm_filepath"]).stem == uid
        )
        original = root / row["audio_filepath"]
        options = [
            original,
            original.with_suffix(".flac"),
            original.with_suffix(".sph"),
            root / "data/flac" / (uid + ".flac"),
            root / (uid + ".sph"),
            root / (uid + ".wav"),
        ]
        ref = root / row["rttm_filepath"]
        if not ref.is_file():
            ref = root / "data/rttm" / (uid + ".rttm")
        if dataset == "dihard3" and uid == catalog["recording"]:
            # NeMo derives the session ID from the audio basename.
            alias = output / (uid + ".flac")
            if not alias.exists():
                alias.symlink_to(pub / "LDC2022S14.flac")
            elif not alias.samefile(pub / "LDC2022S14.flac"):
                raise ValueError(f"Unexpected sample alias {alias}")
            options.append(alias)
            if not ref.is_file():
                ref = pub / "LDC2022S14.rttm"
        if refs and not ref.is_file():
            ref = refdir / (uid + ".rttm")
            ref.write_text("\n".join(lines[uid]) + "\n")
        audio = next((p for p in options if p.is_file()), None)
        if audio is None and disc_audio[uid]:
            if len(disc_audio[uid]) > 1:
                raise ValueError(
                    f"Multiple Disc 8 audio files for {uid}: {disc_audio[uid]}"
                )
            audio = disc_audio[uid][0]
        if audio is None:
            missing_audio.append(uid)
        else:
            info = sf.info(audio)
            if info.channels != 1 or abs(info.duration - row["duration"]) > 0.001:
                raise ValueError(
                    f"{uid} needs a verified full mono waveform with the author duration"
                )
        if ref.is_file():
            labels = load_rttm(ref)
            assert set(labels) == {uid} and len(labels[uid]) == row["num_speakers"]
            if refs:
                assert labels[uid] == refs[uid]
            end = max(
                start + duration
                for speaker in labels[uid]
                for start, duration in speaker
            )
            if end > row["duration"] + 0.001:
                exceeds[uid] = dict(
                    last_reference_end_s=round(end, 6), manifest_s=row["duration"]
                )
        else:
            missing_rttm.append(uid)
        if audio and ref.is_file():
            resolved.append(
                dict(
                    row,
                    audio_filepath=str(audio.absolute()),
                    rttm_filepath=str(ref.absolute()),
                    label="infer",
                    text="-",
                )
            )
    # A partial manifest is explicitly labelled so it cannot masquerade as a benchmark.
    full = len(resolved) == len(rows)
    for filename in ("audio.jsonl", "sample-only.jsonl"):
        (output / filename).unlink(missing_ok=True)
    if resolved:
        (output / ("audio.jsonl" if full else "sample-only.jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in resolved)
        )
    summary = dict(
        dataset=dataset,
        source_sha256=SUMS[dataset],
        author_recordings=len(rows),
        matching_ids=len(ids),
        duration_s=sum(r["duration"] for r in rows),
        speaker_counts=dict(sorted(Counter(r["num_speakers"] for r in rows).items())),
        author_uem_rows=sum(bool(r.get("uem_filepath")) for r in rows),
        local_audio=len(rows) - len(missing_audio),
        local_references=len(rows) - len(missing_rttm),
        ready=len(resolved),
        full=full,
        local_reference_beyond_author_end=exceeds,
        missing_audio=missing_audio,
        missing_rttm=missing_rttm,
    )
    (output / "coverage.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{dataset}: {len(resolved)}/{len(rows)} complete")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dataset", choices=NAMES)
    p.add_argument("manifest", type=Path)
    p.add_argument(
        "root",
        type=Path,
        help="parent of audio/ and rttm/, LDC DIHARD release, or Disc 8 with SPHERE audio",
    )
    p.add_argument("output", type=Path)
    args = p.parse_args()
    bind(args.dataset, args.manifest, args.root, args.output)
