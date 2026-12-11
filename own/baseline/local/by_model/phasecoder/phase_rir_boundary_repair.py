"""Recover the interrupted clean block after a measured T20 boundary failure."""

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
import fcntl
import functools
import hashlib
import json
import multiprocessing
from pathlib import Path
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_fixed_fit import R, RUN, resources
from phase_pipeline_stream import (
    BLOCK_ROOMS,
    SEED,
    UPDATES_PER_BLOCK,
    bounded_room,
    material_draw,
    room,
    rt60,
)
from phase_pipeline_train import ROOT

FAILED = 2179
ORIGINAL = "a2a09c7f00225cfa5ecb5404f38a7775d53bc484ba4afbf1ebd7204c37461081"
REPAIRED = "f89177c8d5378d20d6342e6ce7184b8e713641f7d9a30c0a02dd7899c9b5a4cb"


def prepare_room(i):
    return bounded_room(i) if i == FAILED else room(i)


def verify_compatibility(module):
    root = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    original = subprocess.check_output(["git", "show", f"ee2e34c276:{module.relative_to(root)}"])
    corrected = module.read_bytes()
    assert hashlib.sha256(original).hexdigest() == ORIGINAL
    assert hashlib.sha256(corrected).hexdigest() == REPAIRED
    a, b = ast.parse(original), ast.parse(corrected)
    b.body = [x for x in b.body if getattr(x, "name", None) != "bounded_room"]
    old = next(x for x in a.body if getattr(x, "name", None) == "room")
    new = next(x for x in b.body if getattr(x, "name", None) == "room")
    assert isinstance(old.body[-1], ast.Raise)
    assert ast.unparse(new.body[-1]) == "return bounded_room(room_id)"
    new.body[-1] = old.body[-1]
    assert ast.dump(a) == ast.dump(b)


def repair():
    resources("cpu")
    source = ROOT / "clean"
    module = Path(__file__).resolve().with_name("phase_pipeline_stream.py")
    verify_compatibility(module)
    with (source / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        config = json.loads((source / "config.json").read_bytes())
        assert config["code_sha256"][module.name] == ORIGINAL
        with np.load(source / "resume.npz") as state:
            i = list(state["__names__"]).index("[2]")
            step = int(state[f"{i:04d}"])
        block = step // UPDATES_PER_BLOCK
        assert FAILED // BLOCK_ROOMS == block
        ids = list(range(block * BLOCK_ROOMS, (block + 1) * BLOCK_ROOMS))
        with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context("spawn")) as workers:
            rooms = dict(workers.map(prepare_room, ids))
        recovered = rooms[FAILED]
        c = 3 + FAILED % 6
        baseline = R.make_room(
            [SEED, FAILED],
            used_channels=c,
            materials_for_room=functools.partial(material_draw, FAILED, decay_scale=1.0),
        )
        same = all(np.array_equal(baseline[k], recovered[k]) for k in ("dims", "mics", "srcs", "rt60"))
        assert same and all(0.08 <= t <= 1.42 for t in recovered["measured_rt60"])
        target = source / f"rir-slot-{block % 2}"
        files = {}
        for channels in range(3, 9):
            samples = [(i, rooms[i]) for i in ids if 3 + i % 6 == channels]
            path = target / f"working-rir-{channels}.npz"
            R.write_shard(path, samples)
            files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest = dict(block=block, files=files)
        R.write_json(target / "rir-cache.json", manifest)
        R.write_json(source / "config-before-boundary-refit.json", config)
        R.write_json(
            RUN / "rir-boundary-recovery.json",
            dict(
                step=step,
                room=FAILED,
                previous_failure="No physical realization in RT60 range for room 2179",
                checkpoint_sha256=hashlib.sha256((source / "resume.npz").read_bytes()).hexdigest(),
                target=recovered["rt60"],
                uncorrected_t20=[rt60(h[:c]) for h in baseline["rirs"]],
                refitted_t20=recovered["measured_rt60"],
                scale=recovered["decay_scale"],
                fallback_attempts=recovered["fallback_attempts"],
                geometry_draw=recovered["geometry_draw"],
                same_source_array_and_target=same,
                old_success_branches_ast_identical=True,
                original_source=ORIGINAL,
                revised_source=REPAIRED,
                manifest=manifest,
                source_impulse_sha256=[
                    hashlib.sha256(h.tobytes()).hexdigest() for h in recovered["rirs"]
                ],
            ),
        )
        config["code_sha256"][module.name] = REPAIRED
        R.write_json(source / "config.json", config)
        print(step, FAILED, recovered["measured_rt60"], flush=True)


def cold_replay():
    import time

    resources("cpu")
    expected = json.loads((RUN / "rir-boundary-recovery.json").read_bytes())
    reference = expected.get("source_impulse_sha256")
    if reference is None:
        manifest = expected["manifest"]
        name = f"working-rir-{3 + FAILED % 6}.npz"
        shard = ROOT / "clean" / f"rir-slot-{manifest['block'] % 2}" / name
        raw = shard.read_bytes()
        assert hashlib.sha256(raw).hexdigest() == manifest["files"][name]
        import io

        with np.load(io.BytesIO(raw)) as z:
            data = z["rir"]
            off = z["off"]
            reference = [
                hashlib.sha256(data[off[i] : off[i + 1]].tobytes()).hexdigest()
                for i in np.flatnonzero(z["room"] == FAILED)
            ]
        assert len(reference) == 2
        expected["source_impulse_sha256"] = reference
        R.write_json(RUN / "rir-boundary-recovery.json", expected)
    started = time.monotonic()
    _, recovered = room(FAILED)
    hashes = [hashlib.sha256(h.tobytes()).hexdigest() for h in recovered["rirs"]]
    assert hashes == reference
    R.write_json(
        RUN / "rir-boundary-cold-replay.json",
        dict(
            room=FAILED,
            source_impulse_sha256=hashes,
            t20=recovered["measured_rt60"],
            ordinary_entry_point="room",
            elapsed_seconds=time.monotonic() - started,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cold-replay", action="store_true")
    if parser.parse_args().cold_replay:
        cold_replay()
    else:
        repair()
