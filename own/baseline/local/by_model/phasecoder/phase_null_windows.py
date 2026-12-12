"""Reconstruct possible natural no-source slots from every actual crossed draw in an interval."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_continue_b512 import exact_null_features
from phase_crossed_rooms import (
    physical_room,
    dry_key,
    WINDOW,
    UPDATES_PER_BLOCK,
    ROOM_ID_BASE,
)
from phase_reference import public
from phase_shuffle_train import NROOMS, R, read_crop


def retained_presentations(root, end, candidates):
    counts = Counter()
    blocks = {}
    for path in sorted(
        root.glob("draws-*.npz"), key=lambda p: int(p.stem.split("-")[1])
    ):
        stop = int(path.stem.split("-")[1])
        if stop > end:
            break
        with np.load(path) as z:
            rows = z["slot_and_azimuth"][..., 0].reshape(-1, 16, 32)
        hits = np.isin(rows, candidates).any(2)
        for delta, micro in np.argwhere(hits):
            step = stop - len(rows) + int(delta)
            rng = np.random.default_rng([129817, step, int(micro)])
            c = rng.integers(3, 9)
            first = (step - 10000) // UPDATES_PER_BLOCK
            for block in range(first, first + WINDOW):
                if block not in blocks:
                    ids = np.array(
                        [
                            row[0]
                            for row in json.loads(
                                (root / f"block-{block}.json").read_text()
                            )["ingredients"]
                        ]
                    )
                    channels = 3 + (ROOM_ID_BASE + (ids % (2 * NROOMS)) // 8) % 6
                    blocks[block] = {k: ids[channels == k] for k in range(3, 9)}
            available = np.concatenate(
                [blocks[i][c] for i in range(first, first + WINDOW)]
            )
            chosen = available[rng.integers(len(available), size=32)]
            np.testing.assert_array_equal(chosen, rows[delta, micro])
            kept = rng.random(32) >= R.P_SPEECH_DROP
            counts.update(chosen[kept & np.isin(chosen, candidates)].tolist())
    return counts


def run(root, end, output):
    present = np.zeros(4000000, "i4")
    active = np.zeros_like(present)
    for path in root.glob("draws-*.npz"):
        if int(path.stem.split("-")[1]) > end:
            continue
        with np.load(path) as z:
            slot, az = np.moveaxis(z["slot_and_azimuth"], -1, 0)
        for a, ids in [(present, slot), (active, slot[az != 37])]:
            ix, count = np.unique(ids, return_counts=True)
            a[ix] += count
    assert present.sum() == (end - 10000) * 512
    files = R.libri_files("train-clean-100")
    hp, g, _, r, u = public()
    render = R.make_fns(g, r, hp, u)["wave"]
    feature = jax.jit(lambda x: u.get_mag_phase_features(x, hparams=hp))
    groups = defaultdict(list)
    totals = Counter()
    for slot in np.flatnonzero((present > 0) & (active == 0)):
        ctx, utt, offset = read_crop(dry_key(slot), files)
        if not np.any(ctx):
            totals["wholly_zero_draws"] += int(present[slot])
            continue
        groups[(slot % (2 * NROOMS)) // 8].append((slot, ctx, utt, offset))
    examples = []
    for rid, items in groups.items():
        pairs = physical_room(int(rid))
        for slot, ctx, utt, offset in items:
            pos = slot % 8
            h = pairs[pos // 2][3][pos % 2]
            if R.target_reaches_frame(ctx, h):
                totals["supported_only_drawn_with_dropout"] += int(present[slot])
                continue
            padded = np.pad(h, ((0, 0), (0, R.LH - h.shape[1])))
            wave = np.asarray(
                render(dict(spc=ctx[None], rir=padded[None], keep_s=np.ones(1, "f4")))
            )
            x = np.asarray(feature(wave)).copy()
            zero = np.asarray(feature(np.zeros_like(wave)))[0]
            before = float(np.linalg.norm(x[0] - zero))
            n, changed = exact_null_features(x, np.array([[37, 17, 12]]), zero)
            np.testing.assert_array_equal(x[0], zero)
            assert n == 1
            totals["physically_null_with_history_draws"] += int(present[slot])
            totals["fft_residue_draws"] += int(present[slot]) * changed
            examples.append(
                dict(
                    slot=int(slot),
                    utterance=utt,
                    offset=int(offset),
                    draws=int(present[slot]),
                    feature_error_before=before,
                    feature_error_after=0.0,
                    wave_rms=float(np.sqrt(np.mean(wave**2))),
                )
            )
    retained = retained_presentations(
        root, end, [x["slot"] for x in examples if x["feature_error_before"]]
    )
    for x in examples:
        x["presented_without_dropout"] = retained[x["slot"]]
    totals["residue_presented_without_dropout"] = sum(retained.values())
    output.write_text(
        json.dumps(
            dict(
                until=end,
                samples=int(present.sum()),
                unique_slots=int((present > 0).sum()),
                never_active_slots=int(((present > 0) & (active == 0)).sum()),
                counts=dict(totals),
                examples=examples,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--until", required=True, type=int)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    run(a.root, a.until, a.output)
