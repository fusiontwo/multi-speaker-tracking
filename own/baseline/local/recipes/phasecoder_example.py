"""Execute the release README example with repeatable input and retain its arrays."""
import argparse
from pathlib import Path

import numpy as np
from phasecoder_jax import checkpoint_utils, phasecoder_model, utils

parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
args = parser.parse_args()
mic_positions = np.array([[.0243, .0243, .0241], [.0243, -.0243, -.0241],
                          [-.0243, .0243, -.0241], [-.0243, -.0243, .0241]])
audio = np.random.RandomState(0).randn(1, 160000, 4).astype(np.float32)
model = checkpoint_utils.load_model()
result = checkpoint_utils.eval_step(model, utils.get_mag_phase_features(audio),
                                    phasecoder_model.arbitrary_mic_geometry_embeddings(mic_positions))
assert all(np.isfinite(x).all() for x in result)
np.savez(args.output, audio=audio, mic_positions=mic_positions,
         **dict(zip(('azimuth', 'distance', 'elevation', 'embeddings'), result)))
print('shapes', [x.shape for x in result], 'peak bins', [np.argmax(x, axis=-1).tolist() for x in result[:3]])
