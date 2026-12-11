"""Bounded, deterministic approximations to the paper's RIR and dry snippet populations."""

import functools
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing
from pathlib import Path
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_pipeline_data import R, FS

SEED = 611213
NROOMS = 750000
SNIPPETS = 4000000
BLOCK_ROOMS = 64
UPDATES_PER_BLOCK = 32
MATERIALS = (
    "brickwork",
    "rough_concrete",
    "ceramic_tiles",
    "plasterboard",
    "wooden_lining",
    "glass_window",
    "wooden_door",
    "linoleum_on_concrete",
    "carpet_cotton",
    "curtains_densely_woven",
    "acoustical_plaster_25mm",
    "ceiling_fissured_tile",
    "rockwool_50mm_40kgm3",
)


def material_draw(room_id, dims, target, *, decay_scale=1.0):
    """Use the catalog's 1 kHz coefficients, preserving their rank at the requested Sabine absorption."""
    import pyroomacoustics as pra
    from scipy.optimize import brentq

    rng = np.random.default_rng([SEED, room_id, 13])
    names = rng.choice(MATERIALS, 6)
    coeffs = []
    for name in names:
        data = pra.Material(name).energy_absorption
        coeffs.append(np.interp(1000, data["center_freqs"], data["coeffs"]))
    areas = np.repeat([dims[1] * dims[2], dims[0] * dims[2], dims[0] * dims[1]], 2)
    base = np.clip(coeffs, 1e-4, 0.9999)
    alpha = lambda power: -np.expm1(power * np.log1p(-base))
    power = brentq(lambda p: np.average(alpha(p), weights=areas) - target, 0, 2e6)
    return dict(
        zip(
            ("west", "east", "south", "north", "floor", "ceiling"),
            map(pra.Material, np.clip(alpha(power * decay_scale), 0, 0.99999999)),
            strict=True,
        )
    )


def rt60(h):
    """Broadband T20 fit to the multichannel energy decay between -5 and -25 dB."""
    energy = np.square(h.astype("f8")).sum(0)[::-1].cumsum()[::-1]
    db = 10 * np.log10(np.maximum(energy / energy[0], 1e-20))
    ts = np.flatnonzero((db >= -25) & (db <= -5))
    return float(-60 / np.polyfit(ts / FS, db[ts], 1)[0]) if len(ts) >= 8 else None


def room(room_id):
    channels = 3 + room_id % 6
    # Preserve the first candidate's target. Refit wall losses, then try another geometry if needed.
    target = None
    attempts = 0
    for geometry in range(16):
        scale = 1.0
        best = None
        best_loss = np.inf
        for iteration in range(7):
            seed = [SEED, room_id] if not geometry else [SEED, room_id, geometry]
            walls = functools.partial(material_draw, room_id, decay_scale=scale)
            rec = R.make_room(
                seed,
                materials_for_room=walls,
                used_channels=channels,
                rt60_target=target if geometry else None,
            )
            target = rec["rt60"]
            times = [rt60(h[:channels]) for h in rec["rirs"]]
            attempts += 1
            if any(t is None for t in times):
                break
            ratio = np.mean(times) / target
            loss = abs(np.log(ratio))
            if min(times) >= 0.08 and max(times) <= 1.42 and loss < best_loss:
                best = rec
                best_loss = loss
                best.update(
                    measured_rt60=times,
                    decay_scale=scale,
                    generation_attempts=attempts,
                    geometry_draw=geometry,
                )
                if loss < np.log(1.15):
                    return room_id, best
            scale *= np.clip(ratio, 0.25, 4.0)
        if best is not None:
            return room_id, best
    return bounded_room(room_id)


def bounded_room(room_id):
    """Recover exhausted mean-only calibration by bracketing individual-source T20 bounds."""
    channels = 3 + room_id % 6
    target = None
    attempts = 0
    for geometry in range(16):
        lower = upper = None
        scale = 1.0
        best = None
        best_loss = np.inf
        for _ in range(16):
            seed = [SEED, room_id] if not geometry else [SEED, room_id, geometry]
            rec = R.make_room(
                seed,
                used_channels=channels,
                rt60_target=target if geometry else None,
                materials_for_room=functools.partial(material_draw, room_id, decay_scale=scale),
            )
            target = rec["rt60"]
            times = [rt60(h[:channels]) for h in rec["rirs"]]
            attempts += 1
            if any(t is None for t in times):
                break
            too_long = max(times) > 1.42
            too_short = min(times) < 0.08
            if too_long and too_short:
                break
            ratio = np.mean(times) / target
            loss = abs(np.log(ratio))
            if not (too_long or too_short) and loss < best_loss:
                best_loss = loss
                best = rec
                best.update(
                    measured_rt60=times,
                    decay_scale=scale,
                    geometry_draw=geometry,
                    fallback="bracket_individual_t20",
                    fallback_attempts=attempts,
                )
                if loss < np.log(1.15):
                    return room_id, best
            if too_long or (not too_short and ratio > 1):
                lower = scale
            else:
                upper = scale
            if upper is None:
                scale *= 2
            elif lower is None:
                scale /= 2
            else:
                scale = np.sqrt(lower * upper)
        if best is not None:
            return room_id, best
    raise RuntimeError(f"No physical realization after individual-source refit for room {room_id}")


class Stream:
    def __init__(self, run, noisy=False, simulator=None):
        self.run = run
        self.noise = R.load_esc({1, 2, 3, 4}) if noisy else None
        self.files = R.libri_files("train-clean-100")
        self.decoder = ThreadPoolExecutor(max_workers=4)
        self.cached_excerpt = functools.lru_cache(maxsize=512)(self.excerpt)
        self.simulator = simulator
        self.owns_simulator = simulator is None
        self.bank = {}
        self.block = None
        self.rir_seconds = 0.0
        self.active_ids = set()
        self.slots = set()

    def close(self):
        self.decoder.shutdown()
        self.cached_excerpt.cache_clear()
        if self.owns_simulator and self.simulator is not None:
            self.simulator.shutdown()

    def prepare(self, step):
        block = step // UPDATES_PER_BLOCK
        if block == self.block:
            return
        if R.mem_available_kb() < 14 * 1024 * 1024:
            raise SystemExit("RIR generation requires 14 GiB available")
        then = time.perf_counter()
        first = block * BLOCK_ROOMS
        ids = [(first + j) % NROOMS for j in range(BLOCK_ROOMS)]
        self.bank.clear()
        receipt = self.run / "rir-cache.json"
        metadata = json.loads(receipt.read_text()) if receipt.is_file() else {}
        stored = metadata.get("files", {}) if metadata.get("block") == block else {}
        checks = {}
        missing = {}
        for channels in range(3, 9):
            path = self.run / f"working-rir-{channels}.npz"
            expected = stored.get(path.name)
            digest = (
                hashlib.sha256(path.read_bytes()).hexdigest() if expected and path.exists() else None
            )
            if not expected or digest != expected:
                missing[channels] = [i for i in ids if 3 + i % 6 == channels]
            else:
                checks[path.name] = digest
        if missing:
            if self.simulator is None:
                self.simulator = ProcessPoolExecutor(
                    max_workers=2, mp_context=multiprocessing.get_context("spawn")
                )
            selected = [i for i in ids if 3 + i % 6 in missing]
            results = dict(self.simulator.map(room, selected))
            for channels, subset in missing.items():
                path = self.run / f"working-rir-{channels}.npz"
                rooms = [(i, results.pop(i)) for i in subset]
                expected = stored.get(path.name)
                R.write_shard(path, rooms, expected_sha256=expected)
                checks[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for channels in range(3, 9):
            path = self.run / f"working-rir-{channels}.npz"
            win = R.Window()
            win.shards = {0: R.load_shard(path)}
            win.keys = [0]
            win.counts = [len(win.shards[0]["room"])]
            assert np.array_equal(win.shards[0]["room"][::2], [i for i in ids if 3 + i % 6 == channels])
            self.bank[channels] = win
        R.write_json(receipt, dict(block=block, files=checks))
        self.block = block
        self.rir_seconds += time.perf_counter() - then

    def excerpt(self, slot):
        rng = np.random.default_rng([SEED, int(slot), 41])
        while True:
            file = self.files[rng.integers(len(self.files))]
            with sf.SoundFile(file) as f:
                assert f.samplerate == FS and f.channels == 1
                if len(f) < 4000:
                    continue
                off = int(rng.integers(len(f) - 3999))
                start = max(0, off - R.LH + 1)
                f.seek(start)
                chunk = f.read(off + 4000 - start, dtype="int16")
                assert len(chunk) == off + 4000 - start
                ctx = np.zeros(R.CTX, "i2")
                ctx[-len(chunk) :] = chunk
                return ctx

    def batch(self, step, micro, size):
        rng = np.random.default_rng([SEED, step, micro, int(self.noise is not None)])
        channels = int(rng.integers(3, 9))
        win = self.bank[channels]
        rows = win.shards[0]["room"]
        source_ids = 2 * rows + np.arange(len(rows)) % 2
        candidates = (source_ids[:, None] + 2 * NROOMS * np.arange(3)).ravel()
        slots = rng.choice(candidates[candidates < SNIPPETS], size=size)
        # A slot fixes both its dry crop and its physical RIR across all stages and restarts.
        entry_ids = np.searchsorted(source_ids, slots % (2 * NROOMS), sorter=np.argsort(source_ids))
        entry_ids = np.argsort(source_ids)[entry_ids]
        np.testing.assert_equal(source_ids[entry_ids], slots % (2 * NROOMS))
        unique, inverse = np.unique(slots, return_inverse=True)
        contexts = list(self.decoder.map(self.cached_excerpt, unique))
        pool = [contexts[i] for i in inverse]
        b = R.assemble(
            rng,
            channels,
            size,
            win,
            pool,
            self.noise,
            label_rir_support=True,
            provenance=True,
            room_metadata=True,
            fixed_layout=True,
            aligned_contexts=True,
            entry_ids=entry_ids,
        )
        self.active_ids.update((2 * b["room_id"] + b["entry_index"] % 2).tolist())
        self.slots.update(slots.tolist())
        return b
