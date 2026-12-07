"""Replay the carry arm's actual speech samples through its first constant prediction."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "recipes"))
import phasecoder_1p5m_retrain_20261202 as recipe


def empty_offsets(pcm):
    # Offsets are the start of a 250 ms query. The renderer reads its full left context.
    zero = pcm == 0
    edges = np.flatnonzero(np.diff(zero, prepend=False, append=False)).reshape(-1, 2)
    return [(0 if start == 0 else int(start) + recipe.LH - 1, int(stop) - recipe.FRAME)
            for start, stop in edges if stop - start >= recipe.FRAME]


def replay():
    first = json.loads((here / "phase-first-update.json").read_bytes())
    stream_file = here.parent / "final-20261206/phase/transition-streams.json"
    rng = np.random.default_rng()
    rng.bit_generator.state = json.loads(stream_file.read_bytes())["source"]
    paths = recipe.train_pool_files(9, 900)[:600]
    entries = []
    pcm_hashes = hashlib.sha256()
    for path in paths:
        pcm, rate = sf.read(path, dtype="int16")
        assert pcm.ndim == 1 and rate == recipe.FS and len(pcm) >= recipe.FRAME
        pcm_hashes.update(hashlib.sha256(pcm.tobytes()).digest())
        entries.append((len(pcm), empty_offsets(pcm)))
    hits = []
    bound = 0
    cut = first["transition_step"]
    for step in range(1, cut + 2):
        angles = rng.uniform(-180, 180, 128)
        rng.uniform(1., 3., 128)
        for slot, angle in enumerate(angles):
            idx = int(rng.integers(len(entries)))
            length, runs = entries[idx]
            offset = int(rng.integers(length - recipe.FRAME + 1))
            path = paths[idx]
            if str(step) in first["sample_offsets"]:
                assert [str(path), offset] == first["sample_offsets"][str(step)][slot]
                bound += 1
            if any(lo <= offset <= hi for lo, hi in runs):
                fragment, _ = sf.read(path, start=max(0, offset - recipe.LH + 1),
                                      stop=offset + recipe.FRAME, dtype="int16")
                assert len(fragment) >= recipe.FRAME and not fragment.any()
                hits.append(dict(transition_step=step, slot=slot, utterance=path.stem,
                                 offset=offset, supervised_azimuth_deg=angle))
    assert bound == 384
    result = dict(parent_adam=first["parent_step"], first_constant_batch=cut,
                  through_first_constant=cut*128, through_following_batch=(cut+1)*128,
                  exact_sample_ids_cross_checked=bound, pool_pcm_sha256=pcm_hashes.hexdigest(),
                  streams_sha256=hashlib.sha256(stream_file.read_bytes()).hexdigest(),
                  zero_contexts_at_or_before_first=sum(r["transition_step"] <= cut for r in hits),
                  zero_contexts=hits)
    (here / "phase-transition-silence.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    replay()
