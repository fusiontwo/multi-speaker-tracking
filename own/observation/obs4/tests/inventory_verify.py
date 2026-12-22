"""Independent split verifier. Requires numpy, soundfile. Run from obs4."""

import hashlib, json, itertools, re
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
import soundfile as sf


def digest(f):
    with f.open("rb") as inp:
        h = hashlib.sha256()
        for x in iter(lambda: inp.read(1 << 20), b""):
            h.update(x)
        return h.hexdigest()


def audit(stress=False):
    root = Path("data/splits")
    files = {
        Path(f): h
        for h, f in map(str.split, (root / "SHA256SUMS").read_text().splitlines())
    }
    assert len(files) == 6
    h, f = (root / "confirm.sha256").read_text().split()
    files[Path(f)] = h
    assert set(files) == set(root.glob("*.jsonl"))
    if stress:
        h, f = Path("configs/stress.sha256").read_text().split()
        assert f == "data/manifests/stress.jsonl"
        files[Path(f)] = h
    index = defaultdict(lambda: defaultdict(Counter))
    stats = {}
    for f, h in sorted(files.items()):
        assert digest(f) == h
        kind, split = ("synth", "stress") if f.stem == "stress" else f.stem.split("_")
        t = index[split]
        labels = set()
        rooms = set()
        prefix = set()
        channels = nfiles = nrows = instances = 0
        durations = 0
        for line in f.read_text().splitlines():
            q = json.loads(line)
            nrows += 1
            assert "bmr031" not in line.lower() and "n01_" not in line.lower()
            assert len(q["paths"]) == len(q["sha"])
            t["ID"][q["id"]] += 1
            labels.update(q["spk"])
            instances += len(q["spk"])
            t["speaker_label"].update(q["spk"])
            rooms.add(q["room"])
            t["room_id"][q["room"]] += 1
            if kind == "synth":
                assert len(q["spk"]) == len(set(q["spk"])) == 2
                t["radius"][q["radius"]] += 1
                t["seed"][q["seed"]] += 1
                t["dimensions"][
                    tuple(
                        np.random.default_rng(q["seed"]).uniform([4, 4, 3], [8, 7, 4])
                        if split == "stress"
                        else np.random.default_rng(q["seed"]).uniform(
                            [4, 4, 2.5], [9, 8, 4]
                        )
                    )
                ] += 1
            else:
                annot = Path(q["annot"])
                assert digest(annot) == q["refsha"]
                t["annotation"][q["refsha"]] += 1
                if annot.suffix == ".json":
                    meta = json.loads(
                        annot.with_name("gt_meeting_metadata.json").read_text()
                    )
                    assert meta["Room"] == q["room"] and set(
                        meta["ParticipantAliases"]
                    ) == set(q["spk"])
                    ann = json.loads(annot.read_text())
                    ids = {a["speaker_id"] for a in ann}
                    t["turn_text"][
                        hashlib.sha256(
                            json.dumps(
                                sorted(
                                    (a["start_time"], a["end_time"], a["text"])
                                    for a in ann
                                )
                            ).encode()
                        ).hexdigest()
                    ] += 1
                else:
                    ann = [
                        x.split() for x in annot.read_text().splitlines() if x.strip()
                    ]
                    assert all(x[1] == q["id"] for x in ann)
                    ids = {x[7] for x in ann}
                    prefix.add((q["id"].split("S0")[0], tuple(sorted(ids))))
                assert ids == set(q["spk"])
            sizes = []
            for j, (path, sha) in enumerate(zip(q["paths"], q["sha"])):
                p = Path(path)
                if kind == "synth":
                    assert (
                        p.stem.partition("-")[0] == q["spk"][j] == p.parent.parent.name
                    )
                    t["utterance"][p.stem] += 1
                else:
                    assert q["id"] in path
                t["canonical"][str(p.resolve(strict=True))] += 1
                t["inode"][(p.stat().st_dev, p.stat().st_ino)] += 1
                assert digest(p) == sha
                t["file_bytes"][sha] += 1
                nfiles += 1
                with sf.SoundFile(p) as a:
                    assert a.samplerate == 16000 and a.subtype == "PCM_16"
                    sizes.append(len(a))
                    digests = [hashlib.sha256() for _ in range(a.channels)]
                    n = 0
                    for block in a.blocks(
                        blocksize=65536, dtype="int16", always_2d=True
                    ):
                        n += len(block)
                        for ch, signal in enumerate(
                            np.ascontiguousarray(block.T, dtype="<i2")
                        ):
                            digests[ch].update(signal)
                    assert n == len(a)
                    channels += a.channels
                    for pcm in digests:
                        t["pcm"][pcm.hexdigest()] += 1
            if kind == "synth":
                assert min(sizes) >= (40000 if split == "stress" else 92160)
            else:
                assert len(set(sizes)) == 1
            durations += sum(sizes) if kind == "synth" else sizes[0]
        stats[f.stem] = dict(
            rows=nrows,
            files=nfiles,
            channel_streams=channels,
            labels=len(labels),
            roster_instances=instances,
            rooms=len(rooms),
            hours=round(durations / 16000 / 3600, 6),
            aishell_prefixes=len(prefix),
        )
        print(f, stats[f.stem], flush=True)
    checks = {}
    for x, y in itertools.combinations(sorted(index), 2):
        checks[f"{x}-{y}"] = {
            k: len(set(index[x][k]) & set(index[y][k]))
            for k in sorted(set(index[x]) | set(index[y]))
        }
    duplicates = {
        s: {
            k: sum(c - 1 for c in d.values())
            for k, d in index[s].items()
            if k not in {"radius", "speaker_label", "room_id"}
        }
        for s in index
    }
    summary = dict(
        counts=stats, cross_split_collisions=checks, within_split_repeats=duplicates
    )
    print(json.dumps(summary, indent=1))
    # Re-use of readers from test-clean is restricted to declared supplemental evaluations.
    expected = {"confirm-test": 40}
    if stress:
        expected.update({"confirm-stress": 36, "stress-test": 36})
    for pair, count in expected.items():
        assert checks[pair]["speaker_label"] == count
    assert not any(
        n
        for pair, rows in checks.items()
        for key, n in rows.items()
        if key != "speaker_label" or pair not in expected
    )
    assert not any(n for rows in duplicates.values() for n in rows.values())
    return summary


def check_maps():
    """Optional when spatial feature extraction has finished."""
    for split in ("train", "dev", "test", "confirm"):
        rows = [
            json.loads(line)
            for line in Path(f"data/splits/synth_{split}.jsonl")
            .read_text()
            .splitlines()
        ]
        for n in sorted(
            {{"train": 512, "dev": 128, "test": 384, "confirm": 256}[split], len(rows)}
        ):
            y = []
            for i in range(n // 16):
                with np.load(f"results/raw/maps_{split}_{i:04}.npz") as data:
                    for j, row in enumerate(rows[i * 16 : i * 16 + 16]):
                        dims = np.random.default_rng(row["seed"]).uniform(
                            [4, 4, 2.5], [9, 8, 4]
                        )
                        assert np.allclose(dims, data["room"][j])
                        assert np.allclose(
                            row["radius"], np.linalg.norm(data["xyz"][j], axis=1)
                        )
                    y.extend(data["y"])
            y = np.asarray(y)
            assert y.shape == (n, 576, 2)
            active = y.sum(axis=1) > 0
            labels = {s for row in rows[:n] for s in row["spk"]}
            active_labels = {
                s
                for row, p in zip(rows[:n], active)
                for s, q in zip(row["spk"], p)
                if q
            }
            print(
                split,
                dict(
                    n=n,
                    mix_h=n * 5.76 / 3600,
                    speakers=len(labels),
                    active_speakers=len(active_labels),
                    active_utterances=int(active.sum()),
                    speaker_h=float(y.sum() / 360000),
                    overlap=float((y.sum(-1) == 2).mean()),
                ),
            )


def check_stress():
    rows = [
        json.loads(r)
        for r in Path("data/manifests/stress.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 64
    counts = Counter()
    active = overlap = 0
    for i in range(4):
        with np.load(f"results/raw/audio_stress_{i:04}.npz") as audio:
            x, y, xyz = (audio[k] for k in ("x", "y", "xyz"))
            assert x.shape == (16, 92160, 8) and y.shape == (16, 576, 2)
            assert np.isfinite(x).all()
            for j, r in enumerate(rows[i * 16 : (i + 1) * 16]):
                assert np.allclose(np.linalg.norm(xyz[j], axis=1), r["radius"])
                dropped = np.where(~np.any(x[j], axis=0))[0].tolist()
                assert dropped == ([r["failed"]] if r["fault"] == "drop" else [])
                counts[r["fault"]] += 1
                # Independently reconstruct the clean, pre-RIR energy activity targets.
                for k, src in enumerate(r["paths"]):
                    wave = sf.read(src, dtype="float32", frames=66560)[0]
                    start = (
                        1600
                        if k == 0
                        else min(30000, len(wave) // 2, 92160 - len(wave))
                    )
                    buf = np.zeros(92160)
                    buf[start : start + len(wave)] = wave
                    label = (
                        np.mean(buf.reshape(-1, 160) ** 2, axis=1) > 1e-3 * buf.var()
                    )
                    assert np.array_equal(label, y[j, :, k])
            active += int(y.sum())
            overlap += int((y.sum(-1) == 2).sum())
    assert counts == {"drop": 32, "noise": 32}
    print("stress", counts, "active", active, "overlap", overlap)


def check_prefix():
    lock = Path("configs/cpu_holdout.json")
    assert digest(lock) == Path("configs/cpu_holdout.sha256").read_text().split()[0]
    assert json.loads(lock.read_text())["blocks"] == 125
    masks = []
    current = []
    announcements = []
    ntexts = 0
    ntext_seconds = 0.0
    sum_mismatch = 0
    turns = []
    counts = []
    centers = 50 + np.arange(3000) * 100  # exact 0.1 ms units for RTTM centers
    for line in Path("data/splits/real_test.jsonl").read_text().splitlines():
        r = json.loads(line)
        ann = [z.split() for z in Path(r["annot"]).read_text().splitlines()]
        y = np.zeros((3000, len(r["spk"])), dtype=bool)
        nt = 0
        tg = Path(r["annot"]).with_suffix(".TextGrid").read_text()
        excerpts = [
            (float(a), min(30.0, float(b)), text)
            for a, b, text in re.findall(
                r'xmin = ([\d.]+)\s*xmax = ([\d.]+)\s*text = "([^"]+)"', tg
            )
            if float(a) < 30.0
        ]
        ntexts += len(excerpts)
        numbers = [
            (a, b)
            for a, b, text in excerpts
            if re.match(r"^零[零幺一二][零一二三四五六七八九幺]", text)
        ]
        announcements.append(len(numbers))
        ntext_seconds += sum(b - a for a, b in numbers)
        y2 = np.zeros_like(y)
        for seg in ann:
            a, dur = float(seg[3]), float(seg[4])
            lo, length = round(10000 * a), round(10000 * dur)
            assert abs(lo - 10000 * a) < 0.0001 and abs(length - 10000 * dur) < 0.0001
            ids = (centers >= lo) & (centers < lo + length)
            nt += int(ids.any())
            y[ids, r["spk"].index(seg[7])] = True
            y2[
                max(0, int(np.ceil(a * 100 - 0.5))) : int(
                    np.ceil((a + dur) * 100 - 0.5)
                ),
                r["spk"].index(seg[7]),
            ] = True
        sum_mismatch += int((y2 != y).sum())
        current.append(y2.sum(1))
        masks.append(y.sum(1))
        turns.append(nt)
        counts.append(int(y.any(0).sum()))
    x = np.stack(masks)
    z = np.stack(current)
    print(
        "existing",
        "speaker seconds",
        z.sum() / 100,
        "overlap",
        (z >= 2).sum() / 100,
        "silence",
        (z == 0).sum() / 100,
    )
    print(
        "TextGrid",
        ntexts,
        "numeric",
        sum(announcements),
        "meetings",
        sum(k > 0 for k in announcements),
        "numeric interval seconds",
        ntext_seconds,
        "rounding mismatch frames",
        sum_mismatch,
    )
    print(
        "prefix",
        len(x),
        "turns",
        sum(turns),
        "active",
        sum(counts),
        "hist",
        Counter(counts),
        "overlap seconds",
        (x >= 2).sum() / 100,
        "overlap meetings",
        int((x >= 2).any(1).sum()),
        "speaker seconds",
        x.sum() / 100,
        "silence",
        (x == 0).sum() / 100,
    )


if __name__ == "__main__":
    import sys

    audit("--stress" in sys.argv)
    if "--stress" in sys.argv:
        check_stress()
    if "--maps" in sys.argv:
        check_maps()
    if "--prefix" in sys.argv:
        check_prefix()
