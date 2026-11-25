import numpy as np
from phasecoder_jax import checkpoint_utils
from phasecoder_jax import phasecoder_model
from phasecoder_jax import utils

# 1. Load the pretrained model
model = checkpoint_utils.load_model()

# 2. Define microphone positions (Cartesian coordinates in meters).
#    Example: STARSS23 tetrahedral mic array (4 mics).
#    Reference: https://arxiv.org/pdf/2206.01948
mic_positions = np.array([
    [ 0.0243,  0.0243,  0.0241],  # M1
    [ 0.0243, -0.0243, -0.0241],  # M2
    [-0.0243,  0.0243, -0.0241],  # M3
    [-0.0243, -0.0243,  0.0241],  # M4
])
mic_embeddings = phasecoder_model.arbitrary_mic_geometry_embeddings(
    mic_positions
)

# 3. Prepare audio input.
#    Shape: (batch, num_samples, num_mics)
#    Expected sample rate: 16000 Hz
sample_rate = 16000
duration_s = 0.25
num_samples = int(duration_s * sample_rate)
num_mics = mic_positions.shape[0]
np.random.seed(0)
audio = np.random.randn(1, num_samples, num_mics).astype(np.float32)

# 4. Extract magnitude-phase features
mag_phase = utils.get_mag_phase_features(audio)

# 5. Run inference
azimuth, distance, elevation, embeddings = checkpoint_utils.eval_step(
    model, mag_phase, mic_embeddings
)

# azimuth:   (batch, 38) softmax over 360° in 10° bins (37 + no-source)
# distance:  (batch, 13) softmax over distance bins (0.1 to 6.0 m + no-source)
# elevation: (batch, 18) softmax over elevation bins, (17 + no-source)
# embeddings: (batch, 256) spatial embeddings for downstream tasks
print("Predicted azimuth bin:", int(np.argmax(azimuth, axis=-1)[0]))
print("Predicted distance bin:", int(np.argmax(distance, axis=-1)[0]))
print("Predicted elevation bin:", int(np.argmax(elevation, axis=-1)[0]))
