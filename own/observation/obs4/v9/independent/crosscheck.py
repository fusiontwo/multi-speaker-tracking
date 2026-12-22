"""Audit actual frozen splits with deterministic, label-free opposite-pair delay analysis."""

from audit import *


def stats(y):
    k = y.sum(1)
    return dict(
        frames=len(y),
        ref=int(k.sum()),
        silence=int((k == 0).sum()),
        ov=int((k >= 2).sum()),
        three=int((k >= 3).sum()),
        events=int(((k >= 2) & ~np.r_[False, k[:-1] >= 2]).sum()),
        present=int((y.sum(0) > 0).sum()),
        under10s=int(((y.sum(0) > 0) & (y.sum(0) < 1000)).sum()),
    )


def run():
    cfg = OUT.parent / "configs"
    for l in (cfg / "split.sha256").read_text().splitlines():
        s, p = l.split()
        assert sha(Path(p).read_bytes()) == s
    expected = {row["id"]: row for row in read(OUT / "frozen.json")}
    inventory = {r["path"]: r for r in lines(PROJ / "data/inventory.jsonl")}
    previous = defaultdict(set)
    lags = []
    windows = []
    for split in ("train", "dev", "test"):
        values = defaultdict(set)
        num = 0
        frames = 0
        for row in read(cfg / (split + ".json")):
            mid = row["id"]
            sources = list(map(Path, row["paths"]))
            meta = read(sources[0].parent.parent / "gt_meeting_metadata.json")
            assert (
                set(meta["ParticipantAliases"]) == set(row["spk"])
                and meta["meeting_id"] == mid
                and meta["Room"] == row["room"]
            )
            values["meeting"].add(mid)
            values["alias"].update(row["spk"])
            values["room"].add(row["room"])
            assert len(sources) == 7
            for p, s in zip(sources, row["sha"]):
                assert (
                    inventory["benchmark-datasets/" + "/".join(p.parts[-6:])]["lfs"][
                        "oid"
                    ]
                    == s
                )
                assert s not in values["sha"]
                values["sha"].add(s)
            path = Path(row["annot"])
            assert sha(path.read_bytes()) == row["refsha"]
            values["ref"].add(row["refsha"])
            values["transcript"].add(transcript(path))
            num += 1
            n = sf.info(sources[0]).frames
            frames += n
            if split == "test":
                saved = expected.pop(mid)
                assert (
                    n == saved["samples"]
                    and saved["sha"] == row["sha"]
                    and saved["refsha"] == row["refsha"]
                )
                t = row["start"] // 160
                sz = row["blocks"] * 24
                assert row["start"] == (n // 7680 - 50) * 3840 and sz == 2400
                y = np.zeros((sz, len(row["spk"])), bool)
                for x in read(path):
                    a, b = map(frame, (x["start_time"], x["end_time"]))
                    if a < t + sz and b > t:
                        y[
                            max(0, a - t) : min(sz, b - t),
                            row["spk"].index(x["speaker_id"]),
                        ] = True
                windows.append(dict(id=mid, **stats(y)))
            # exact same 2s, 12 equally spaced segments per meeting
            idx = np.arange(1, 24, 2) * ((n - 32000) // 24)
            chunks = []
            for p in sources:
                with sf.SoundFile(p) as f:
                    assert f.samplerate == 16000 and len(f) == n and f.channels == 1

                    def load(i):
                        f.seek(i)
                        return f.read(32000, dtype="float32")

                    chunks.append(np.stack([load(i) for i in idx]))
            x = np.stack(chunks, 2)
            F = np.fft.rfft(x * np.hanning(32000)[None, :, None], axis=1)
            z = F[:, :, 1:] * np.conj(F[:, :, [0]])
            r = np.fft.irfft(z / np.maximum(1e-10, abs(z)), axis=1)
            grid = np.arange(-64, 65)
            delays = grid[abs(r[:, grid, :]).argmax(1)]
            for start, lag in zip(idx, delays):
                lags.append(
                    dict(
                        split=split,
                        id=mid,
                        start=int(start),
                        **{f"ch{k + 1}": int(v) for k, v in enumerate(lag)},
                    )
                )
        for key in values:
            assert not previous[key].intersection(values[key])
            previous[key].update(values[key])
        subset = [q for q in lags if q["split"] == split]
        x = np.asarray([[q[f"ch{i + 1}"] for i in range(6)] for q in subset])
        offs = (x[:, :3] + x[:, 3:]) / 2
        print(split, num, frames / 16000, {k: len(v) for k, v in values.items()})
        print(
            "lag",
            sorted(Counter(x.flatten()).items()),
            "opposite pair mean",
            np.median(offs),
            np.percentile(offs, [5, 95]),
            "exact -3",
            float((offs == -3).mean()),
            "frac out of ±2 after +3",
            float((abs(x + 3) > 2).mean()),
        )
    assert not expected
    csvout("delay.csv", lags)
    csvout("window.csv", windows)
    print("window total", {k: sum(q[k] for q in windows) for k in list(windows[0])[1:]})


if __name__ == "__main__":
    run()
