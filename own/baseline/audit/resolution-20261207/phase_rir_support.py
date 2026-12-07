"""Check whether nonempty dry contexts can label a physically silent 250 ms RIR output."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]/"recipes"))
import phasecoder_1p5m_retrain_20261202 as recipe


def inspect(x, h):
    # For n in [start, end), a nonzero tap k can receive input only from x[n-k].
    start = recipe.LH-1
    end = start+recipe.FRAME
    taps = np.flatnonzero(np.any(h != 0, axis=0))
    assert len(taps)
    left = start-int(taps[-1])
    right = end-int(taps[0])
    return left, right, bool(np.any(x[left:right]))


def measure(split):
    dev = split == "dev"
    shard = recipe.VALBANK if dev else sorted(recipe.RING.glob("shard-*.npz"))[0]
    pool = recipe.load_pool(recipe.val_pool_files() if dev else recipe.train_pool_files(0,600), threads=1)
    window = recipe.Window()
    window.shards = {0:recipe.load_shard(shard)}
    window.keys = [0]
    window.counts = [len(window.shards[0]["length"])]
    results = {}
    for channels in range(3,9):
        rng = np.random.default_rng([recipe.SEED_VAL if dev else recipe.SEED_TRAIN,channels,0])
        missing = []
        count = 0
        for offset in range(0,recipe.CFG["val_per_mics"],128):
            batch = recipe.assemble(rng,channels,128,window,pool,label_empty_context=True)
            for i in np.flatnonzero(batch["keep_s"]):
                x, h = batch["spc"][i], batch["rir"][i]
                assert x.any()
                left, right, present = inspect(x,h)
                count += 1
                if present:
                    continue
                nonzero = np.flatnonzero(x)
                # Independently enumerate all occupied source samples and check if
                # any nonzero channel tap can reach the requested output interval.
                for ir in h:
                    taps = np.flatnonzero(ir)
                    earliest = np.searchsorted(taps,recipe.LH-1-nonzero)
                    latest = np.searchsorted(taps,recipe.LH-1+recipe.FRAME-nonzero)
                    assert np.array_equal(earliest,latest)
                output = np.fft.irfft(np.fft.rfft(x.astype(np.float64),recipe.NFFT) *
                    np.fft.rfft(h.astype(np.float64),recipe.NFFT),recipe.NFFT)[:,recipe.LH-1:recipe.LH-1+recipe.FRAME]
                missing.append(dict(index=offset+int(i),current_label=batch["lab"][i].tolist(),
                    input_sha256=hashlib.sha256(x.tobytes()).hexdigest(),rir_sha256=hashlib.sha256(h.tobytes()).hexdigest(),
                    dry_support=[int(nonzero[0]),int(nonzero[-1])],admitted_source_interval=[left,right],
                    fft_peak=float(np.abs(output).max())))
        results[channels]=dict(samples=recipe.CFG["val_per_mics"],active=count,silent_with_nonempty_context=missing)
    return dict(shard=str(shard),sha256=hashlib.sha256(shard.read_bytes()).hexdigest(),microphones=results)


if __name__ == "__main__":
    output = here/"phase-rir-support.json"
    pending = output.with_suffix(".pending")
    pending.write_text(json.dumps({split:measure(split) for split in ("dev","train")},indent=1)+"\n")
    pending.replace(output)
