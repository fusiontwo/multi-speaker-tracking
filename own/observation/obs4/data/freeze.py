from pathlib import Path
import soundfile as sf, json, hashlib, numpy as np
from collections import defaultdict


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


root = Path("/home/yereum/speech-official-XyMSS1/data")
out = Path("data/splits")


def freeze():
    rng = np.random.default_rng(411)
    sets = defaultdict(dict)
    for split, folder, count in zip(
        ["train", "dev", "test"],
        ["train-clean-100", "dev-clean", "test-clean"],
        [8192, 384, 384],
    ):
        files = sorted(
            (root / "librispeech-spatex-train/LibriSpeech" / folder).glob("*/*/*.flac")
        )
        rng.shuffle(files)
        selected = []
        for file in files:
            if sf.info(file).frames < 92160:
                continue
            if (
                len(selected) % 2
                and file.parent.parent.name == selected[-1].parent.parent.name
            ):
                continue
            selected.append(file)
            if len(selected) == count * 2:
                break
        assert len(selected) == count * 2
        rows = []
        for i in range(count):
            a, b = selected[2 * i : 2 * i + 2]
            rows.append(
                dict(
                    id=f"{split}{i:05}",
                    seed=int(rng.integers(2**31)),
                    paths=[str(a), str(b)],
                    sha=[digest(a), digest(b)],
                    spk=[p.parent.parent.name for p in (a, b)],
                    room=f"{split}_{i}",
                    radius=float(
                        rng.choice(
                            dict(
                                train=[0.035, 0.045, 0.055, 0.07],
                                dev=[0.04],
                                test=[0.06],
                            )[split]
                        )
                    ),
                )
            )
        sets[split]["synth"] = rows
    D = sorted(
        Path("../../data/notsofar/raw/benchmark-datasets")
        .resolve()
        .glob("*/*/MTG/*/gt_meeting_metadata.json")
    )
    for split, room, n in [("train", "ROOM_10030", 8), ("dev", "ROOM_10036", 4)]:
        rows = []
        for f in D:
            meta = json.loads(f.read_text())
            if meta["Room"] != room:
                continue
            paths = [f.parent / "mc_plaza_0" / f"ch{i}.wav" for i in range(7)]
            annot = f.parent / "gt_transcription.json"
            assert len(set(sf.info(x).frames for x in paths)) == 1
            rows.append(
                dict(
                    id=f.parent.name,
                    room=room,
                    spk=meta["ParticipantAliases"],
                    paths=list(map(str, paths)),
                    sha=[digest(x) for x in paths],
                    annot=str(annot),
                    refsha=digest(annot),
                )
            )
        sets[split]["real"] = rows[:n]
    rows = []
    for f in sorted((root / "aishell4/test/wav").glob("*.flac")):
        annot = f.parent.parent / "TextGrid" / (f.stem + ".rttm")
        rows.append(
            dict(
                id=f.stem,
                room=f.stem[2:6],
                spk=sorted(
                    set(
                        l.split()[7]
                        for l in annot.read_text().splitlines()
                        if l.strip()
                    )
                ),
                paths=[str(f)],
                sha=[digest(f)],
                annot=str(annot),
                refsha=digest(annot),
            )
        )
    sets["test"]["real"] = rows
    seen = defaultdict(set)
    for split, ss in sets.items():
        for typ, rows in ss.items():
            print(
                split,
                typ,
                len(rows),
                len(set(s for r in rows for s in r["spk"])),
                flush=True,
            )
            for k in ["id", "spk", "sha", "room", "paths", "refsha", "radius"]:
                vals = [
                    item
                    for r in rows
                    if k in r
                    for item in (r[k] if isinstance(r[k], list) else [r[k]])
                ]
                if k in ("sha", "paths", "id", "refsha"):
                    assert len(vals) == len(set(vals)), k
                assert not seen[k].intersection(vals), k
                seen[k].update(vals)
            dest = out / f"{typ}_{split}.jsonl"
            payload = "".join(json.dumps(r) + "\n" for r in rows)
            if dest.exists():
                assert dest.read_text() == payload
            else:
                dest.write_text(payload)
    files = sorted(f for f in out.glob("*.jsonl") if "confirm" not in f.name)
    (out / "SHA256SUMS").write_text("".join(f"{digest(p)}  {p}\n" for p in files))


if __name__ == "__main__":
    freeze()
