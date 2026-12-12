"""Build aligned 16 kHz NOTSOFAR trials from original annotations."""

import hashlib
import json
import random
import re
import unicodedata
import wave
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
OWN = HERE.parents[1]
PROPOSAL = OWN / "proposal"
OUT = HERE / "manifests"
FS = 16000


def read(path):
    return json.loads(path.read_text())


def save(name, data):
    path = OUT / name
    with path.with_suffix(".tmp").open("w") as f:
        for record in data:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    path.with_suffix(".tmp").replace(path)


def cleaned(text):
    text = re.sub(r"<[^>]*>", " ", unicodedata.normalize("NFKC", text))
    return " ".join(re.findall(r"[^\W_]+(?:['’][^\W_]+)*", text.casefold()))


def seed(key):
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "big")


def free_parts(lo, hi, others):
    cursor = lo
    for a, b in sorted(others):
        if b <= cursor or a >= hi:
            continue
        if cursor < a:
            yield cursor, a
        cursor = max(cursor, b)
    if cursor < hi:
        yield cursor, hi


def build():
    OUT.mkdir(exist_ok=True)
    frozen = read(HERE / "development-cohort.json")
    earlier_baselines = set(frozen["prior_asr_diarization"])
    first_pass = set(frozen["initial_run"])
    prior = set(frozen["prior_902_616"])
    broader = set(frozen["prior_protocol_c"])
    raw = OWN / "data/notsofar/raw/benchmark-datasets"
    files = sorted(
        [
            *raw.glob("*/*/MTG/*/gt_transcription.json"),
            *(PROPOSAL / "data/supplement").glob("*/*/MTG/*/gt_transcription.json"),
        ]
    )
    md_cache = next(PROPOSAL.glob("experiments/E01*/results/*/source_metadata_cache"))
    flows, trials, enroll, histories, audio, labels = [], [], [], [], [], []
    used_ids, fingerprints = set(), {}
    for path in files:
        folder = path.parent
        meeting = folder.name
        split, version = path.parts[-5:-3]
        if meeting in used_ids:
            raise ValueError(f"Repeated meeting {meeting}")
        used_ids.add(meeting)
        meta = folder / "gt_meeting_metadata.json"
        if not meta.exists():
            meta = md_cache / split / version / "MTG" / meeting / meta.name
        md = read(meta)
        people = sorted(md["ParticipantAliases"])
        random.Random(seed(meeting)).shuffle(people)
        ids = {p: chr(65 + i) for i, p in enumerate(people)}
        redact = re.compile(r"\b(?:" + "|".join(map(re.escape, people)) + r")\b", re.I)
        annotation = read(path)
        fingerprint = hashlib.sha256(
            json.dumps(
                sorted((r["start_time"], r["end_time"], cleaned(r["text"])) for r in annotation)
            ).encode()
        ).hexdigest()
        if fingerprint in fingerprints:
            raise ValueError(f"Duplicate annotated conversation: {meeting} and {fingerprints[fingerprint]}")
        fingerprints[fingerprint] = meeting
        paths = [folder / "mc_plaza_0" / f"ch{i}.wav" for i in range(7)]
        download = (
            HERE / "assets/notsofar/benchmark-datasets" / split / version / "MTG" / meeting / "mc_plaza_0"
        )
        if not paths[0].is_file() and download.exists():
            paths = [download / p.name for p in paths]
        complete = all(p.is_file() for p in paths)
        frames = None
        if complete:
            lengths = []
            for p in paths:
                with wave.open(str(p)) as wav:
                    assert wav.getframerate() == FS and wav.getnchannels() == 1
                    lengths.append(wav.getnframes())
            assert len(set(lengths)) == 1
            frames = lengths[0]
        turns = []
        for idx, r in enumerate(annotation):
            a, b = [round(float(r[k]) * FS) for k in ("start_time", "end_time")]
            if a < 0 or b <= a or (frames is not None and b > frames):
                continue
            turns.append(
                dict(
                    uid=f"{meeting}-{idx:04d}",
                    speaker=ids[r["speaker_id"]],
                    lo=a,
                    hi=b,
                    text=redact.sub("[person]", cleaned(r["text"])),
                    words=r.get("word_timing") or [],
                )
            )
        turns.sort(key=lambda t: (t["lo"], t["hi"], t["uid"]))
        speakers = sorted(ids.values())
        options = {k: defaultdict(list) for k in ("whole", "clean", "flex")}
        for t in turns:
            others = [
                o for o in turns if o["speaker"] != t["speaker"] and o["hi"] > t["lo"] and o["lo"] < t["hi"]
            ]
            t["active"] = sorted({t["speaker"], *(o["speaker"] for o in others)})
            if not t["text"]:
                continue
            segments = []
            for a, b in free_parts(t["lo"], t["hi"], [(o["lo"], o["hi"]) for o in others]):
                if b - a < FS * 0.75:
                    continue
                whole = a == t["lo"] and b == t["hi"]
                text = (
                    t["text"]
                    if whole
                    else redact.sub(
                        "[person]",
                        cleaned(
                            " ".join(
                                w[0] for w in t["words"] if a <= round(w[1] * FS) < round(w[2] * FS) <= b
                            )
                        ),
                    )
                )
                if not text:
                    continue
                item = dict(meeting=meeting, uid=t["uid"], speaker=t["speaker"], lo=a, hi=b, text=text)
                segments.append(item)
                if whole and b - a >= 2 * FS:
                    options["whole"][t["speaker"]].append(item)
            if segments:
                options["flex"][t["speaker"]].append(max(segments, key=lambda r: r["hi"] - r["lo"]))
                strict = next((r for r in segments if r["hi"] - r["lo"] >= 2 * FS), None)
                if strict:
                    options["clean"][t["speaker"]].append(strict)
        history = "legacy902" if meeting in prior else "prior_C" if meeting in broader else "outside_A_B_C"
        role = {"train_set": "train", "dev_set": "dev", "eval_set": "test"}[split]
        if history != "outside_A_B_C":
            role = "dev" if split == "dev_set" else "explore"
        if role in frozen and meeting not in frozen[role]:
            role = "explore"
        if meeting in earlier_baselines or meeting in first_pass:
            role = "explore"
        flow = dict(
            meeting=meeting,
            split=split,
            role=role,
            prior=history,
            roster=len(ids),
            seven_channels=complete,
            transcript_sha256=fingerprint,
            prior_baseline=meeting in earlier_baselines,
            first_pass=meeting in first_pass,
        )
        for method, by_spk in options.items():
            selected = [
                t for s in speakers for t in sorted(by_spk[s], key=lambda t: (t["hi"], t["uid"]))[:5]
            ]
            cutoff = max(t["hi"] for t in selected) if len(selected) == len(ids) * 5 else None
            if method == "flex" and cutoff is not None:
                selected = [
                    t
                    for s in speakers
                    for t in sorted(
                        (r for r in by_spk[s] if r["hi"] <= cutoff),
                        key=lambda r: (r["hi"] - r["lo"] < 2 * FS, r["hi"], r["uid"]),
                    )[:5]
                ]
            enrollment_ids = {t["uid"] for t in selected}
            targets = [
                t
                for t in turns
                if cutoff is not None and t["lo"] >= cutoff and t["text"] and t["uid"] not in enrollment_ids
            ]
            flow[method + "_targets"] = len(targets)
            flow[method + "_cutoff"] = cutoff
            if method == "whole" or not targets:
                continue
            if method == "flex" and (flow["clean_targets"] or role != "test"):
                continue
            flow["protocol"] = method
            flow["evaluation_targets"] = len(targets)
            enroll.extend(dict(**r, role=role) for r in selected)
            histories.extend(
                dict(meeting=meeting, **{k: t[k] for k in ("uid", "speaker", "lo", "hi", "text")})
                for t in turns
                if t["text"]
            )
            audio.append(
                dict(
                    meeting=meeting,
                    role=role,
                    channels=[str(p.resolve()) for p in paths],
                    available=complete,
                )
            )
            collisions = defaultdict(set)
            for t in turns:
                if t["text"]:
                    collisions[t["text"]].add(t["speaker"])
            for t in targets:
                trials.append(
                    dict(
                        meeting=meeting,
                        uid=t["uid"],
                        lo=t["lo"],
                        hi=t["hi"],
                        role=role,
                        audio_available=complete,
                        candidates=speakers,
                        text=t["text"],
                    )
                )
                labels.append(
                    dict(
                        uid=t["uid"],
                        speaker=t["speaker"],
                        active=t["active"],
                        collision=len(collisions[t["text"]]),
                    )
                )
        flows.append(flow)
    for name, rows in [
        ("meetings", flows),
        ("targets", trials),
        ("enrollment", enroll),
        ("oracle_history", histories),
        ("recordings", audio),
        ("scoring_key", labels),
    ]:
        save(name + ".jsonl", rows)
    print(
        "Meetings with post-enrollment targets",
        Counter((r["role"], r["seven_channels"]) for r in flows if r.get("evaluation_targets")),
    )
    print("Targets", Counter((r["role"], r["audio_available"]) for r in trials))
    print("Whole-utterance enrollment", Counter(r["role"] for r in flows if r["whole_targets"]))


if __name__ == "__main__":
    build()
