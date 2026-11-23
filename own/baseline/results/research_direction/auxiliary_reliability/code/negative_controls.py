"""Source silence controls on genuine array audio, native frozen model outputs and explicitly constructed foils."""

import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import soundfile as sf

from context import BASE, FS, OUT, POLICIES, PRE, load, stable
from auxlib import STEMS, manifests
from blind_features import Embeddings, acoustic, spatial
from extract_aux import Reference
from stream_io import raw_block, beam_pair
from verify_aux import score_table


def score_pairs(cases):
    rows = []
    with TemporaryDirectory(dir="/dev/shm") as tmp:
        encoder = Embeddings(tmp)
        for at in range(0, len(cases), 16):
            part = cases[at : at + 16]
            embs = encoder.batch([y for _, _, y in part])
            for (metadata, x, y), emb in zip(part, embs):
                rows.append(dict(**metadata, **acoustic(y), **spatial(x, y), **emb))
    frame = pd.DataFrame(rows)
    weights = load(PRE / "verifier.json")
    for mode in POLICIES:
        scores, _ = score_table(frame, weights, mode)
        frame[mode] = scores
        frame[mode + "_accept"] = scores >= weights["models"][mode]["threshold"]
    return frame


def choose(recordings, meta, mapping):
    selected = []
    for sid, r in recordings.items():
        if r["dataset"] != "libricss":
            continue
        ref = Reference(r, meta["libricss", sid], mapping[sid])
        dry, _ = sf.read(r["stem"], dtype="float32", always_2d=True)
        for kind in ["background", "post_speech", "singleton"]:
            options = []
            for b in range(4, len(dry) // FS - 1):
                if kind == "singleton":
                    if (
                        ref.cover[b].max() < 0.98
                        or ref.cover[b - 1 : b + 2].max(0).astype(bool).sum() != 1
                    ):
                        continue
                    around = dry[b * FS - FS // 4 : (b + 1) * FS + FS // 4]
                    power = (around**2).mean(0)
                    mask = power > 1e-10
                    if mask.sum() != 1 or power.max() < 1e-5:
                        continue
                else:
                    # Actual playback waveform and annotated activity must both be silent, including guards.
                    before = 0.35 if kind == "background" else 0.05
                    n = int(before * FS)
                    if ref.grid.reshape(-1, ref.grid.shape[-1])[
                        b * 100 - int(before * 100) : (b + 1) * 100 + 20
                    ].any():
                        continue
                    quiet = dry[b * FS - n : (b + 1) * FS + FS // 5]
                    if np.max(np.abs(quiet)) > 1 / 32768:
                        continue
                    past = dry[(b - 1) * FS : b * FS - n]
                    recent = float(np.max(np.mean(past**2, 0)))
                    if kind == "post_speech" and recent < 1e-5:
                        continue
                    if kind == "background" and recent >= 1e-5:
                        continue
                options.append(b)
            chosen = sorted(options, key=lambda b: stable(f"{sid}/{kind}/{b}"))
            for b in chosen[: (3 if kind != "singleton" else 1)]:
                selected.append(
                    dict(session=sid, parent=r["parent"], block=b, kind=kind, raw=r["raw"][0])
                )
    return pd.DataFrame(selected)


def get_native(selection, folder):
    config = Path(folder) / "selected.csv"
    selection.to_csv(config, index=False)
    subprocess.run(
        [
            str(BASE / ".venv-gpu/bin/python"),
            str(Path(__file__).with_name("native_control.py")),
            str(config),
            str(folder),
        ],
        check=True,
    )


def db(wave):
    return 10 * np.log10(max(float(np.mean(wave**2)), 1e-14))


def residual_fraction(alternative, original):
    # Permit arbitrary scaling, a mixture of the two comparator slots, DC and +/-1 sample shifts.
    samples = np.column_stack(
        [np.roll(alternative, k, axis=0) for k in [-1, 0, 1]] + [np.ones(len(original))]
    )
    fit = np.linalg.lstsq(samples, original, rcond=1e-6)[0]
    return float(np.sum((original - samples @ fit) ** 2) / max(float(np.sum(original**2)), 1e-14))


def main():
    recordings = load(PRE / "recordings.json")
    meta = manifests()
    mapping = {r["session"]: r for r in map(json.loads, STEMS.open())}
    selection = choose(recordings, meta, mapping)
    selection.to_csv(OUT / "control_manifest.csv", index=False)
    rows = []
    # Bound working memory; intermediate native waveform crops exist only in tmpfs until the batch is scored.
    with TemporaryDirectory(dir="/dev/shm") as folder:
        get_native(selection, folder)
        for start in range(0, len(selection), 12):
            batch = []
            for index, r in selection.iloc[start : start + 12].iterrows():
                x = raw_block(recordings[r.session], r.block)
                with np.load(Path(folder) / f"{index}.npz") as packet:
                    y = packet["original"]
                    alt = packet["counterfactual"]
                delta = residual_fraction(alt, y[:, 1])
                level = db(y[:, 1])
                changed = level - db(alt[:, 1])
                info = dict(
                    session=r.session,
                    parent=r.parent,
                    block=r.block,
                    selection=r.kind,
                    raw_dbfs=db(x),
                    native_dbfs=level,
                    context_residual_fraction=delta,
                    context_gain_db=changed,
                )
                if r.kind != "singleton":
                    # Non-silent *actual* output with component specific to separation context.
                    # Playback absence certifies the event independently of its verifier features.
                    category = (
                        "native_context_artifact"
                        if level >= -85 and delta >= 0.50 and changed >= 3
                        else "native_background_or_tail"
                    )
                    batch.append((info | dict(kind=category, truth="NON_SPEECH"), x, y))
                    continue
                beam, _ = beam_pair(x)
                primary = beam[:, 0]
                batch.append(
                    (
                        info | dict(kind="digital_silence", truth="SILENCE"),
                        x,
                        np.column_stack([primary, np.zeros(FS, dtype="float32")]),
                    )
                )
                # An explicit synthetic speech-shaped interference, at the real secondary RMS.
                rng = np.random.default_rng(int(stable(r.session)[:8], 16))
                shaped = np.fft.irfft(
                    abs(np.fft.rfft(primary)) * np.exp(1j * rng.uniform(-np.pi, np.pi, FS // 2 + 1)),
                    n=FS,
                )
                shaped *= max(float(np.std(beam[:, 1])), 1e-6) / max(float(np.std(shaped)), 1e-9)
                batch.append(
                    (
                        info | dict(kind="constructed_phase_scramble", truth="ARTIFACT"),
                        x,
                        np.column_stack([primary, shaped.astype("float32")]),
                    )
                )
            if batch:
                rows.append(score_pairs(batch))
    pd.concat(rows, ignore_index=True).to_csv(OUT / "negative_controls.csv", index=False)


if __name__ == "__main__":
    main()
