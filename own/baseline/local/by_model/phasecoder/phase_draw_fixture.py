"""Materialize a recorded B512 microbatch from its RIR and speech manifest without running the encoder."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_shuffle_train import PREFILLED, R, read_crop
from phase_room_cache import unpack
from phase_pipeline_data import convolution


def run(folder, cache, output):
    with np.load(folder / "draws-16.npz") as data:
        selected = data["slot_and_azimuth"][0, :32]
    files = R.libri_files("train-clean-100")
    wanted = set(selected[:, 0].tolist())
    rng = np.random.default_rng([129817, 0, 0])
    channels = int(rng.integers(3, 9))
    candidates = []
    slots = {}
    rooms = {}
    for i in range(len(PREFILLED)):
        block = json.loads((folder / f"block-{i}.json").read_text())
        candidates.extend(
            row[0]
            for row in block["ingredients"]
            if 3 + ((row[0] % 1500000) // 2) % 6 == channels
        )
        matches = {row[0]: row for row in block["ingredients"] if row[0] in wanted}
        if matches:
            slots.update(matches)
            for rid, xyz, src, hs in unpack(cache / f"block-{i}.npz"):
                rooms[rid] = xyz, src, hs
    picked = np.array(candidates)[rng.integers(len(candidates), size=32)]
    np.testing.assert_array_equal(picked, selected[:, 0])
    silent = rng.random(32) < R.P_SPEECH_DROP
    waves = []
    mics = []
    labels = []
    manifest = []
    for (slot, y), dropped in zip(selected, silent, strict=True):
        _, name, start, sha = slots[int(slot)]
        rid, k = divmod(int(slot) % 1500000, 2)
        xyz, src, hs = rooms[rid]
        dry, voice, offset = read_crop(slot, files)
        assert (voice, offset) == (name, start)
        h = hs[k]
        assert hashlib.sha256(h.tobytes()).hexdigest() == sha
        xyz = xyz - rooms[rid][0].mean(axis=0)
        target, _ = R.source_targets(src[k : k + 1] - rooms[rid][0].mean(axis=0))
        wave = convolution(dry, h)
        label = target[0]
        if dropped:
            wave.fill(0)
        if dropped or not R.target_reaches_frame(dry, h):
            label = np.array([37, 17, 12])
        assert label[0] == y
        waves.append(wave)
        mics.append(xyz)
        labels.append(label)
        manifest.append(
            dict(
                slot=int(slot),
                utterance=voice,
                offset=offset,
                source_rir_sha256=sha,
                source_dropped=bool(dropped),
            )
        )
    output.mkdir(exist_ok=False, parents=True)
    path = output / "batch.npz"
    np.savez_compressed(
        path, wave=np.stack(waves), geometry=np.stack(mics), labels=np.stack(labels)
    )
    proof = dict(
        scope="first actual B512 draw, 32 time-domain examples rendered by independent scipy convolution",
        samples=32,
        frames=4000,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        inputs=manifest,
    )
    (output / "manifest.json").write_text(json.dumps(proof, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    run(a.scratch, a.cache, a.output)
