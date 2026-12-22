"""Additional NOTSOFAR audit. Run from obs4 with numpy and soundfile."""

from collections import defaultdict, Counter
from decimal import Decimal as D
from pathlib import Path
import csv, hashlib, itertools, json, os
import soundfile as sf
import numpy as np

OUT = Path(__file__).resolve().parent
PROJ = Path("../../proposal").resolve()
DATA = PROJ / "data/supplement"
SEEN = (
    PROJ
    / "experiments/E12_realistic_segmentation/results/20261203T233924KST/diarizen_predictions"
)


def sha(x):
    return hashlib.sha256(x).hexdigest()


def read(p):
    return json.loads(p.read_text())


def lines(p):
    return [json.loads(l) for l in p.read_text().splitlines()]


def csvout(name, rows):
    with (OUT / name).open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def exact(y, rate):
    p = rate * D(str(y))
    assert p == int(p)
    return int(p)


def frame(t):
    return (exact(t, 1000000) + 4999) // 10000


def transcript(p):
    return sha(
        json.dumps(
            sorted((x["text"], x["start_time"], x["end_time"]) for x in read(p))
        ).encode()
    )


def lag_check(x):
    # 2s windows centered in each of 12 equal spans. GCC-PHAT peaks only diagnostic.
    n = 32000
    a = np.stack(
        [x[i : i + n] for i in np.arange(1, 24, 2) * ((len(x) - n) // 24)]
    ).astype("f")
    f = np.fft.rfft(a * np.hanning(n)[None, :, None], axis=1)
    c = f[:, :, 1:] * f[:, :, [0]].conj()
    r = np.fft.irfft(c / np.maximum(1e-10, abs(c)), axis=1)
    delay = np.arange(-64, 65)
    z = delay[abs(r[:, delay, :]).argmax(1)]
    return z


def main():
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    prior = defaultdict(set)
    prev = []
    for p in [
        *Path("data/splits").glob("*.jsonl"),
        Path("data/manifests/stress.jsonl"),
        Path("data/manifests/ali.json"),
    ]:
        for row in lines(p) if p.suffix == ".jsonl" else read(p):
            prior["meeting"].add(row["id"])
            prior["speaker"].update(row["spk"])
            prior["sha"].update(row["sha"])
            prior["room"].add(row["room"])
            if row.get("annot"):
                prior["ref"].add(row["refsha"])
                if row["annot"].endswith(".json"):
                    prior["transcript"].add(transcript(Path(row["annot"])))
            for f in row["paths"]:
                prior["path"].add(str(Path(f).resolve()))
                prev.append(f)
    inventory = {r["path"]: r for r in lines(PROJ / "data/inventory.jsonl")}
    channels = []
    meetings = []
    names = defaultdict(set)
    hashes = defaultdict(set)
    records = []
    for path in sorted(DATA.glob("*_set/*/MTG/*/mc_plaza_0/ch0.wav")):
        p = path.parent.parent
        split = p.relative_to(DATA).parts[0]
        id = p.name
        meta = read(p / "gt_meeting_metadata.json")
        annot = p / "gt_transcription.json"
        segments = read(annot)
        (dev,) = [
            d
            for d in read(p / "devices.json")
            if d["device_name"] == "plaza_0" and d["is_mc"]
        ]
        files = [f"mc_plaza_0/ch{i}.wav" for i in range(7)]
        assert dev["wav_file_names"].split(",") == files and dev["channels_num"] == 7
        spk = meta["ParticipantAliases"]
        assert set(spk) == set(x["speaker_id"] for x in segments)
        assert (
            meta["meeting_id"] == id
            and len(set(spk)) == len(spk) == meta["NumParticipants"]
        )
        names[split].update(spk)
        for k, values in [
            ("meeting", [id]),
            ("room", [meta["Room"]]),
            ("speaker", spk),
            ("ref", [sha(annot.read_bytes())]),
            ("transcript", [transcript(annot)]),
        ]:
            assert not set(values) & prior[k], (k, values)
            if k not in ("speaker", "room"):
                assert not hashes[k].intersection(values)
            hashes[k].update(values)
        for f in ["gt_meeting_metadata.json", "gt_transcription.json", "devices.json"]:
            buf = (p / f).read_bytes()
            key = "benchmark-datasets/" + str((p / f).relative_to(DATA))
            assert (
                hashlib.sha1(f"blob {len(buf)}\0".encode() + buf).hexdigest()
                == inventory[key]["oid"]
            )
        data = []
        digests = []
        for j, f in enumerate(files):
            file = p / f
            key = "benchmark-datasets/" + str(file.relative_to(DATA))
            s = sha(file.read_bytes())
            assert (
                s == inventory[key]["lfs"]["oid"]
                and str(file.resolve()) not in prior["path"]
                and s not in prior["sha"]
                and s not in hashes["sha"]
            )
            hashes["sha"].add(s)
            digests.append(s)
            info = sf.info(file)
            v, sr = sf.read(file, dtype="int16")
            assert (
                info.subtype == "PCM_16"
                and info.channels == 1
                and sr == 16000
                and len(v) == info.frames
                and np.any(v)
            )
            hp = sha(v.astype("<i2", copy=False).tobytes())
            assert hp not in hashes["pcm"]
            hashes["pcm"].add(hp)
            channels.append(
                dict(
                    id=id,
                    channel=j,
                    path=str(file),
                    samples=len(v),
                    sha=s,
                    pcm_sha=hp,
                    clips=int(((v == 32767) | (v == -32768)).sum()),
                )
            )
            data.append(v)
        X = np.stack(data, 1)
        n = len(X)
        lags = lag_check(X)
        for j, ch in enumerate(channels[-7:]):
            ch["lags"] = " ".join(map(str, lags[:, j - 1])) if j else ""
        y = np.zeros(((n + 159) // 160, len(spk)), int)
        yf = np.zeros_like(y, bool)
        bad = 0
        ct = set()
        for x in segments:
            i = spk.index(x["speaker_id"])
            a = x["start_time"]
            b = x["end_time"]
            bad += not (0 <= a < b <= n / 16000)
            y[max(0, frame(a)) : frame(b), i] += 1
            yf[max(0, int(np.ceil(100 * a - 0.5))) : int(np.ceil(100 * b - 0.5)), i] = (
                True
            )
            if "ct_wav_file_name" in x:
                ct.add(x["ct_wav_file_name"])
        k = (y > 0).sum(1)
        ov = k >= 2
        row = dict(
            id=id,
            split=split,
            room=meta["Room"],
            aliases=",".join(spk),
            tags=meta["Hashtags"],
            spk=len(spk),
            segments=len(segments),
            bad_segment=bad,
            duplicate=int((y > 1).sum()),
            boundary_diff=int(((y > 0) != yf).sum()),
            samples=n,
            meta_delta_samples=round(meta["MeetingDurationSec"] * 16000 - n, 5),
            frames=len(k),
            silence=int((k == 0).sum()),
            voice=int(k.sum()),
            overlap=int(ov.sum()),
            overlap_events=int((ov & ~np.r_[False, ov[:-1]]).sum()),
            triple=int((k >= 3).sum()),
            peak=int(k.max()),
            over3samples=int((abs(lags) > 3).sum()),
            max_lag=int(abs(lags).max()),
            history=(SEEN / f"{id}.json").exists(),
            ct_found=sum((p / f).exists() for f in ct),
            ct_referenced=len(ct),
        )
        meetings.append(row)
        records.append(dict(**row, sha=digests, refsha=sha(annot.read_bytes())))
        print(id, n / 16000, row["overlap"], row["history"], flush=True)
    csvout("audio.csv", channels)
    csvout("meetings.csv", meetings)
    (OUT / "frozen.json").write_text(json.dumps(records, indent=2))
    print("speakers", dict(names), "shared", set.intersection(*names.values()))
    print("old files", len(prev))
    print("unique", {k: len(v) for k, v in hashes.items()})
    print({k: sum(r[k] for r in meetings) for k in list(meetings[0])[5:]})
    lengths = {c["samples"] for c in channels}
    count = 0
    for f in prev:
        if sf.info(f).frames in lengths:
            count += 1
            x = sf.read(f, dtype="int16", always_2d=True)[0]
            assert not hashes["pcm"].intersection(
                sha(v.astype("<i2", copy=False).tobytes()) for v in x.T
            )
    print("same sample count", count)


if __name__ == "__main__":
    main()
