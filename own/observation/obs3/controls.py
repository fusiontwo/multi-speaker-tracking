"""Paired LibriSpeech + shoebox RIR design. Angles in degrees, coordinates in metres."""

import itertools

import numpy as np
import soundfile as sf
from scipy.signal import fftconvolve

from manifest import FS, HERE, OWN, save, seed

ANGLES = (5, 10, 15, 30, 60, 90)
SIRS = (0, -6, -12, -18, -24)
DURATIONS = (0.25, 0.5, 0.75, 1.0, 2.0)
BASE = HERE / "assets/stems"
LIBRI = next(OWN.glob("acoustic-spatial-linguistic*/data/LibriSpeech"))
ring = np.deg2rad(np.arange(6) * 60)
MICS = np.vstack(([0.0, 0.0, 0.0], 0.0425 * np.column_stack([np.cos(ring), np.sin(ring), np.zeros(6)])))
CENTER = np.array([3.3, 2.8, 1.4])
ROOM = np.array([7.0, 6.0, 3.0])


def response(angle):
    theta = np.deg2rad(angle)
    src = CENTER + 1.5 * np.array([np.cos(theta), np.sin(theta), 0.0])
    h = np.zeros((2048, 7))
    for tile in itertools.product(range(-2, 3), repeat=3):
        order = sum(abs(v) for v in tile)
        if order > 2:
            continue
        n = np.array(tile)
        image = n * ROOM + np.where(n % 2, ROOM - src, src)
        distance = np.linalg.norm(image - (MICS + CENTER), axis=1)
        for mic, (d, delay) in enumerate(zip(distance, distance * FS / 343)):
            indices = int(delay) + np.arange(-12, 13)
            kernel = np.hanning(25) * np.sinc(indices - delay)
            h[indices, mic] += (0.60**order) / (4 * np.pi * d) * kernel / kernel.sum()
    return h.astype(np.float32)


def capture(path, seconds):
    """Choose a high-activity source crop using disjoint 50 ms RMS frames."""
    wave, sr = sf.read(path, dtype="float32")
    assert sr == FS and wave.ndim == 1
    n = int(seconds * FS)
    frames = wave[: len(wave) // 800 * 800].reshape(-1, 800)
    energy = (frames**2).mean(1)
    floor = energy.max() * 0.004
    count = np.convolve(energy > floor, np.ones(n // 800), mode="valid")
    offset = int(np.argmax(count)) * 800
    if count.max() < 0.80 * (n // 800):
        return None
    crop = wave[offset : offset + n]
    return offset, crop / np.sqrt(np.mean(crop**2))


def design(subset, name, count, people_filter=None):
    rng = np.random.default_rng(seed(name))
    pool = {}
    for d in sorted((LIBRI / subset).iterdir()):
        if not d.is_dir() or (people_filter and not people_filter(d.name)):
            continue
        paths = sorted(p for p in d.glob("*/*.flac") if sf.info(p).duration >= 3)
        rng.shuffle(paths)
        if len(paths) > 2:
            pool[d.name] = paths
    speakers = sorted(pool)
    pairs = list(itertools.combinations(speakers, 2))
    rng.shuffle(pairs)
    enrollment = {s: str(pool[s].pop()) for s in speakers}
    rows = []
    for a, b in pairs:
        if rng.random() < 0.5:
            a, b = b, a
        signals = []
        paths = []
        starts = []
        for s in (a, b):
            while pool[s]:
                p = pool[s].pop()
                chosen = capture(p, 2.0)
                if chosen is not None:
                    start, wav = chosen
                    paths.append(str(p))
                    starts.append(start)
                    signals.append(wav)
                    break
        if len(signals) != 2:
            continue
        pair = f"{name}-{len(rows):03d}"
        rivals = rng.choice([s for s in speakers if s not in (a, b)], size=2, replace=False).tolist()
        ref = int(rng.integers(360))
        direction = int(rng.choice([-1, 1]))
        offsets = rng.choice(np.arange(110, 251, 10), size=2, replace=False).tolist()
        candidates = [a, b, *rivals]
        rng.shuffle(candidates)
        rows.append(
            dict(
                pair=pair,
                split=name,
                weak=a,
                strong=b,
                decoys=rivals,
                candidates=candidates,
                ref_deg=ref,
                sign=direction,
                decoy_offsets=offsets,
                files=paths,
                starts=starts,
                enrollment={s: enrollment[s] for s in candidates},
            )
        )
        if len(rows) == count:
            break
    if len(rows) != count:
        raise ValueError((name, len(rows), count))
    return rows


def seats(row, angle):
    ref = row["ref_deg"]
    return {
        row["strong"]: ref,
        row["weak"]: (ref + row["sign"] * angle) % 360,
        **{
            s: (ref + row["decoy_offsets"][0] + v) % 360
            for s, v in zip(row["decoys"], [0, row["sign"] * angle])
        },
    }


def stems(row):
    stored = BASE / (row["pair"] + ".npz")
    if stored.exists():
        with np.load(stored) as data:
            return {k: data[k] for k in data.files}
    source = []
    for path, start in zip(row["files"], row["starts"]):
        x, sr = sf.read(path, start=start, frames=2 * FS, dtype="float32")
        source.append(x / np.sqrt(np.mean(x * x)))
    data = {}
    for i, angle in [(1, None), *((0, a) for a in ANGLES)]:
        az = row["ref_deg"] + (row["sign"] * angle if angle else 0)
        h = response(az)
        data[str(angle) if angle else "strong"] = fftconvolve(source[i][:, None], h, axes=0)[
            : 2 * FS
        ].astype("float32")
    rng = np.random.default_rng(seed(row["pair"]))
    data["noise"] = rng.normal(
        0, rms(data["strong"][:, 0]) * 10 ** (-35 / 20), data["strong"].shape
    ).astype("float32")
    np.savez(stored, **data)
    return data


def rms(x):
    return np.sqrt(np.mean(x.astype("float64") ** 2))


def crop_start(n, anchor):
    return max(0, min(2 * FS - n, anchor - n // 2))


def paired_crop(row):
    # Require simultaneous dry speech energy in at least half of each crop's 25-ms frames.
    dry = [
        sf.read(path, start=start, frames=2 * FS, dtype="float32")[0]
        for path, start in zip(row["files"], row["starts"])
    ]
    power = [np.mean(x.reshape(-1, 400) ** 2, axis=1) for x in dry]
    both = (power[0] > 0.004 * max(power[0])) & (power[1] > 0.004 * max(power[1]))
    for anchor in sorted(range(8000, 24001, 400), key=lambda v: (abs(v - FS), v)):
        occupancy = {}
        for sec in DURATIONS:
            n = round(sec * FS)
            start = crop_start(n, anchor) // 400
            occupancy[sec] = float(both[start : start + n // 400].mean())
        if min(occupancy.values()) >= 0.5:
            return anchor, occupancy
    raise ValueError("No qualifying shared speech crop in " + row["pair"])


def mix(data, angle, sir, duration=2.0, anchor=FS):
    n = round(duration * FS)
    start = crop_start(n, anchor)
    crop = slice(start, start + n)
    a, b, noise = [data[k][crop] for k in (str(angle), "strong", "noise")]
    g = 10 ** (sir / 20) * rms(b[:, 0]) / rms(a[:, 0])
    actual = 20 * np.log10(rms(g * a[:, 0]) / rms(b[:, 0]))
    assert abs(actual - sir) < 1e-4
    return (b + np.float32(g) * a + noise).astype("float32"), g, actual


if __name__ == "__main__":
    BASE.mkdir(exist_ok=True, parents=True)
    # Disjoint LibriSpeech speakers across train, development and test.
    # Test split has 40 speakers. The two halves of dev-clean supply independent head training and tuning.
    dev_people = sorted(p.name for p in (LIBRI / "dev-clean").iterdir() if p.is_dir())
    rng = np.random.default_rng(421)
    rng.shuffle(dev_people)
    rows = (
        design("dev-clean", "train", 120, lambda s: s in dev_people[:25])
        + design("dev-clean", "dev", 32, lambda s: s in dev_people[25:])
        + design("test-clean", "test", 200)
    )
    save("pairs.jsonl", rows)

    def conditions():
        for row in rows:
            data = stems(row)
            for angle, sir in itertools.product(ANGLES, SIRS):
                _, g, actual = mix(data, angle, sir)
                yield dict(
                    pair=row["pair"], split=row["split"], angle=angle, sir=sir, gain=g, actual_sir=actual
                )

    save("spatial_conditions.jsonl", conditions())
