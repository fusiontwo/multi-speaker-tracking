"""Cross speech over rooms and source locations in a deterministic clean population."""

import functools
import hashlib
import time

import jax
import numpy as np

from phase_compact_ism import fast_room, OmniShoebox
from phase_pipeline_stream import material_draw, rt60
from phase_shuffle_train import NROOMS, R, SNIPPETS, read_crop

# Each group has eight fully simulated Cartesian source positions, one geometry
# and one wall configuration. Four virtual pairs preserve the frozen cache format.
ROOMS_PER_BLOCK = 8
BLOCKS = (2 * NROOMS + 63) // 64
ROOM_ID_BASE = 3_500_000
UPDATES_PER_BLOCK = 8
WINDOW = 48


def additional_rir(rec, position, materials):
    model = OmniShoebox(
        rec["dims"], fs=R.FS, materials=materials, max_order=rec["order_used"]
    )
    model.add_source(position)
    model.add_microphone_array(rec["mics"].T)
    model.compute_rir()
    length = max(len(channel[0]) for channel in model.rir)
    h = np.zeros((8, length))
    for i, channel in enumerate(model.rir):
        h[i, : len(channel[0])] = channel[0]
    remaining = np.cumsum((h * h).sum(0)[::-1])[::-1]
    end = int(np.searchsorted(-remaining / remaining[0], -1e-6)) + 1
    return h[:, : min(end, R.LH)].astype("f2")


def physical_room(index):
    for retry in range(32):
        seed = ROOM_ID_BASE + index + 6_000_000 * retry
        _, rec = fast_room(seed)
        c = 3 + seed % 6
        mics = rec["mics"][:c]
        positions = list(rec["srcs"])
        responses = [r[:c] for r in rec["rirs"]]
        walls = material_draw(
            seed, rec["dims"], rec["e_abs"], decay_scale=rec["decay_scale"]
        )
        rng = np.random.default_rng([712003, seed])
        for _ in range(96):
            xyz = rng.uniform(0.1, rec["dims"] - 0.1)
            if np.linalg.norm(xyz - mics.mean(0)) < 0.1:
                continue
            h = additional_rir(rec, xyz, walls)[:c]
            decay = rt60(h)
            if decay is not None and 0.08 <= decay <= 1.42:
                positions.append(xyz)
                responses.append(h)
            if len(positions) == 8:
                return [
                    (
                        4 * index + k,
                        mics,
                        np.stack(positions[2 * k : 2 * k + 2]),
                        responses[2 * k : 2 * k + 2],
                    )
                    for k in range(4)
                ]
    raise RuntimeError(
        f"Unable to realize eight calibrated sources for physical room {index}"
    )


def read_block(index, pool):
    start = index * ROOMS_PER_BLOCK
    tick = time.monotonic()
    rooms = [
        pair
        for pairs in pool.map(
            physical_room, range(start, min(start + ROOMS_PER_BLOCK, NROOMS // 4))
        )
        for pair in pairs
    ]
    return rooms, dict(
        block=index, origin="crossed_full_rir", generation_s=time.monotonic() - tick
    )


def dry_key(slot):
    visit, source = divmod(slot, 2 * NROOMS)
    physical, position = divmod(source, 8)
    cohort, room = divmod(physical, 8)
    # In each group an identical dry crop occurs at one different source in
    # every room. Each RIR is paired with two or three distinct dry crops.
    return 3 * (cohort * 8 + (position + 3 * room + visit) % 8) + visit


def fill(loaded, files, render, feature):
    rooms, proof = loaded
    batches = {c: [] for c in range(3, 9)}
    ingredients = []
    tick = time.monotonic()

    decode_seconds = 0.0

    @functools.lru_cache(maxsize=64)
    def crop(key):
        nonlocal decode_seconds
        started = time.monotonic()
        excerpt = read_crop(key, files)
        decode_seconds += time.monotonic() - started
        return excerpt

    for virtual, xyz, sources, filters in rooms:
        centered = xyz - xyz.mean(0)
        labels, _ = R.source_targets(sources - xyz.mean(0))
        for k, h in enumerate(filters):
            sha = hashlib.sha256(h.tobytes()).hexdigest()
            for slot in range(virtual * 2 + k, SNIPPETS, 2 * NROOMS):
                dry, utt, offset = crop(dry_key(slot))
                y = labels[k] if R.target_reaches_frame(dry, h) else (37, 17, 12)
                batches[len(xyz)].append((slot, dry, h, centered, y))
                ingredients.append((slot, utt, offset, sha))
    proof.update(
        crop_s=time.monotonic() - tick,
        decode_s=decode_seconds,
        distinct_decodes=crop.cache_info().misses,
        ingredients=ingredients,
    )
    component_times = dict(h2d=0.0, convolution=0.0, stft=0.0, d2h=0.0)
    ready = {}
    tick = time.monotonic()
    for c, entries in batches.items():
        if not entries:
            continue
        ids, feats, coords, labels = [], [], [], []
        for start in range(0, len(entries), 16):
            batch = entries[start : start + 16]
            group = batch + [batch[-1]] * (16 - len(batch))
            h = np.zeros((16, c, R.LH), "f2")
            for j, (_, _, response, _, _) in enumerate(group):
                h[j, :, : response.shape[1]] = response
            tensors = dict(
                spc=np.stack([r[1] for r in group]), rir=h, keep_s=np.ones(16, "f4")
            )
            if proof["block"] % 64 == 0:
                t = time.monotonic()
                tensors = jax.block_until_ready(jax.device_put(tensors))
                component_times["h2d"] += time.monotonic() - t
                t = time.monotonic()
                wave = jax.block_until_ready(render(tensors))
                component_times["convolution"] += time.monotonic() - t
                t = time.monotonic()
                result = jax.block_until_ready(feature(wave))
                component_times["stft"] += time.monotonic() - t
                t = time.monotonic()
                feats.extend(np.asarray(result)[: len(batch)])
                component_times["d2h"] += time.monotonic() - t
            else:
                feats.extend(np.asarray(feature(render(tensors)))[: len(batch)])
            ids.extend(r[0] for r in batch)
            coords.extend(R.mpe_batch(np.stack([r[3] for r in batch])).astype("f4"))
            labels.extend(r[4] for r in batch)
        ready[c] = tuple(map(np.asarray, (ids, feats, coords, labels)))
    proof.update(
        render_stft_h2d_return_s=time.monotonic() - tick,
        resident_bytes=sum(x.nbytes for values in ready.values() for x in values),
    )
    if proof["block"] % 64 == 0:
        proof["synchronized_seconds"] = component_times
    return ready, proof
