"""Run the released PhaseCoder encoder on independent 250 ms waveform windows."""
import argparse
import json
from pathlib import Path
import time

import jax
import numpy as np
import soundfile as sf

from .extractor import HEADS, WINDOWS, PhaseCoderExtractor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--geometry', type=Path)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--output', type=Path, default=Path('results/logs/phasecoder_smoke.json'))
    args = parser.parse_args()
    if args.smoke:
        positions = np.array([[.0243, .0243, .0241], [.0243, -.0243, -.0241],
                              [-.0243, .0243, -.0241], [-.0243, -.0243, .0241]])
        wave = np.random.default_rng(2026).standard_normal((4000, 4)).astype('float32') * .01
        rate = 16000
        source = 'upstream README STARSS23 tetrahedral example; synthetic test input only'
    else:
        if not args.input or not args.geometry:
            parser.error('Supply audio and its ordered microphone geometry')
        wave, rate = sf.read(args.input, dtype='float32', always_2d=True)
        geometry = json.loads(args.geometry.read_text())
        positions, source = geometry['positions_m'], geometry['source']
        if not source:
            raise ValueError('Supply the source of the ordered microphone positions')

    model = PhaseCoderExtractor()
    size = WINDOWS['paper_250ms']
    batch_size = min(8, max(1, len(wave) // size))
    start = time.perf_counter()
    outputs = model.extract(wave, rate, positions, batch_size=batch_size)
    elapsed = time.perf_counter() - start
    result = dict(status='pretrained_synthetic_smoke_only' if args.smoke else 'completed',
                  seed=2026, devices=[str(d) for d in jax.devices()],
                  audio_shape=[1, *wave.shape], output_shapes=[list(outputs[k].shape) for k in HEADS],
                  window_samples=size, windows=len(outputs['start_sample']),
                  unscored_tail_samples=outputs['unscored_tail_samples'], first_call_seconds=elapsed,
                  geometry_source=source, checkpoint_tree_sha256=model.checkpoint_sha256,
                  loaded_checkpoint_leaves=model.loaded_leaves, doa_error=None,
                  upstream_commit='7db2e47c4653041d5a526236f6f61e44debf3efa')
    if args.smoke:
        features = model._features(wave[None])
        mic = model._geometry(positions)
        start = time.perf_counter()
        for head in model._step(model.model, features, mic):
            head.block_until_ready()
        result.update(feature_shape=list(features.shape), warm_model_seconds=time.perf_counter()-start)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output.with_suffix('.npz'), **outputs)
    args.output.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
