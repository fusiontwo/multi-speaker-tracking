# Copyright 2026 Google LLC
# Adapted for AMI Encoder Lab. Local names and imports changed. See licenses/SOURCES.md.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Microphone invariant transformer model."""

from flax import nnx
import jax.numpy as jnp
import numpy as np
from . import attention


def _generate_sinusoidal_encoding(
    embedding_dim: int, max_len: int
) -> np.ndarray:
  """Generates a sinusoidal positional encoding."""
  pe_np = np.zeros((max_len, embedding_dim))
  position_np = np.arange(0, max_len, dtype=np.float32)[:, np.newaxis]

  # Calculate the sinusoidal positional encodings:
  # PE(pos, 2i) = sin(pos / 10000^(2i/d_model))
  div_term_np = np.exp(
      np.arange(0, embedding_dim, 2) * (-np.log(10000.0) / embedding_dim)
  )
  pe_np[:, 0::2] = np.sin(position_np * div_term_np)
  pe_np[:, 1::2] = np.cos(position_np * div_term_np)
  pe_np = pe_np[np.newaxis, :]

  return pe_np


class SinusoidalPositionalEncoding(nnx.Module):
  """Adds sinusoidal positional embeddings to the input.

  It is not a learned encoding, so can extend to arbitrary sequences.
  It is based on the original implementation of sinusoidal positional
  embeddings in the Transformer paper: https://arxiv.org/abs/1706.03762
  This class simply adds positional encodings to the input, without changing
  shape. Input and output shapes are: (batch_size, seq_len, embedding_dim)

  Attributes:
    embedding_dim: The dimension of the embedding.
    max_len: The maximum length of the sequence.
  """

  def __init__(self, embedding_dim: int, max_len: int = 5000):
    self.embedding_dim = embedding_dim
    self.max_len = max_len

    # Create matrix of [1, MaxLen, HiddenDim] representing the positional
    # encoding. This computation is done once during initialization.
    pe_np = _generate_sinusoidal_encoding(self.embedding_dim, self.max_len)

    # Store as a JAX array, which is not learnable.
    self.pe = nnx.Variable(pe_np, collection="buffers")

  def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
    seq_len = x.shape[1]

    return x + self.pe.value[:, :seq_len, :]


class SinusoidalPositionalEncodingFrames(nnx.Module):
  """Creates sinusoidal positional embeddings for each frame of microphones.

  For example, if we have 3 cls tokens, 6 microphones and 2 frames (seq_len =
  3+6*2=15), the embeddings indexes will be as follows:
  [0, 1, 2, 3,3,3,3,3,3, 4,4,4,4,4,4].
  Each CLS token will get unique embedding, while consecutive microphones in a
  frame will share the same embedding. The idea is to help the model to
  differentiate between frames.

  This class simply adds positional encodings to the input, without changing
  shape. Input and output shapes are: (batch_size, seq_len, embedding_dim)

  Attributes:
    embedding_dim: The dimension of the embedding.
    max_len: The maximum length of the sequence.
    num_cls_tokens: The number of CLS tokens.
  """

  def __init__(
      self,
      embedding_dim: int = 256,
      max_len: int = 5000,
      num_cls_tokens: int = 3,
  ):
    self.embedding_dim = embedding_dim
    self.max_len = max_len
    self.num_cls_tokens = num_cls_tokens

    pe_np = _generate_sinusoidal_encoding(self.embedding_dim, self.max_len)

    # Store as a JAX array, which is not learnable.
    self.pe = nnx.Variable(jnp.asarray(pe_np), collection="buffers")

  def __call__(
      self, x: jnp.ndarray, num_mics: int, seq_len: int
  ) -> jnp.ndarray:
    consecutive_elements = num_mics
    unique_indices = jnp.arange(seq_len)
    grouped_input_indices = unique_indices - self.num_cls_tokens
    grouped_indices = self.num_cls_tokens + (
        grouped_input_indices // consecutive_elements
    )
    is_unique = unique_indices < self.num_cls_tokens
    effective_pos_indices = jnp.where(
        is_unique, unique_indices, grouped_indices
    )
    encodings_to_add = self.pe[:, effective_pos_indices, :]

    return x + encodings_to_add


class SpatialBackbone(nnx.Module, pytree=False):
  """Spatial encoder with microphone position embeddings.

  This model adds additional positional embeddings for each mic. This should
  allow the model to be mic geometry agnostic, given the coordinates of the
  mics.

  Input shape: (batch_size, num_frames, num_features, num_channels), where
      num_features = 2 * (window_size // 2 + 1) and num_channels = 2 * num_mics.
  Output shape - 4 tensors: [azimuth, dist, elevation, x]
      azimuth: (batch_size, num_output_azimuths)
      dist: (batch_size, num_output_distance)
      elevation: (batch_size, num_output_elevation)
      x: (batch_size, embedding_dim)

  Attributes:
    embedding_dim: The dimension of the embedding.
    num_transformer_blocks: The number of transformer blocks.
    comb_size_single_mic: The size of the combined features for a single mic.
    num_heads: The number of heads in the transformer.
    ff_dim: The dimension of the feed-forward layer.
  """

  def __init__(self, rngs: nnx.Rngs, hparams):
    self.hparams = hparams
    self.embedding_dim = self.hparams.transformer_embed_dim
    self.num_transformer_blocks = self.hparams.transformer_num_blocks
    self.num_cls_tokens = self.hparams.transformer_num_cls_tokens
    self.comb_size_single_mic = 2 * (self.hparams.window_size // 2 + 1)
    self.num_heads = self.hparams.transformer_num_heads
    self.ff_dim = self.hparams.transformer_ff_dim

    # 2. Linear Projection of each embedding to embedding_dim
    self.proj_layer = nnx.Linear(
        self.comb_size_single_mic, self.embedding_dim, rngs=rngs
    )

    self.sin_embedding_layer_frames = SinusoidalPositionalEncodingFrames(
        embedding_dim=self.embedding_dim,
        num_cls_tokens=self.num_cls_tokens,
    )
    self.sin_embeddings = SinusoidalPositionalEncoding(
        embedding_dim=self.embedding_dim,
    )

    self.transformer_block_list = [
        attention.TransformerSelfAttentionBlock(
            embed_dim=self.embedding_dim,
            num_heads=self.num_heads,
            ff_dim=self.ff_dim,
            rngs=rngs,
        )
        for _ in range(self.num_transformer_blocks)
    ]

    self.dense_azimuth = nnx.Linear(
        in_features=self.embedding_dim,
        out_features=self.hparams.num_output_azimuths,
        rngs=rngs,
    )
    self.dense_dist = nnx.Linear(
        in_features=self.embedding_dim,
        out_features=self.hparams.num_output_distance,
        rngs=rngs,
    )

    self.dense_elevation = nnx.Linear(
        in_features=self.embedding_dim,
        out_features=self.hparams.num_output_elevation,
        rngs=rngs,
    )

    self.cls_tokens = nnx.Param(
        nnx.initializers.glorot_uniform()(
            rngs.params(),
            (1, self.num_cls_tokens, self.embedding_dim),
            jnp.float32,
        )
    )
    self.dense_1 = nnx.Linear(
        in_features=self.embedding_dim,
        out_features=self.embedding_dim,
        rngs=rngs,
    )

    self.dense_2 = nnx.Linear(
        in_features=self.embedding_dim,
        out_features=self.embedding_dim,
        rngs=rngs,
    )

  def __call__(self, x, mic_positional_embedding, train):
    # x is input with shape (batch, frames, features, channels)
    batch_size = x.shape[0]
    num_mics = x.shape[3] // 2
    num_frames = x.shape[1]

    # Repeat the mic positional embedding num_frames times.
    mic_positional_embedding = mic_positional_embedding[:, :num_mics, :]
    mic_positional_embedding = jnp.repeat(
        mic_positional_embedding, num_frames, axis=1
    )

    # We want each patch to have mag and phase components from one mic.
    mags, phases = jnp.split(x, 2, axis=3)
    x = jnp.concatenate([mags, phases], axis=2)
    # Transpose to (batch, frames, mics, [phase, mag])
    x = jnp.transpose(x, (0, 1, 3, 2))
    # Reshape to patches as (batch, frames*mics, [mag,phase])
    x = jnp.reshape(
        x,
        (batch_size, num_frames * num_mics, -1),
    )
    x = self.proj_layer(x)

    # Prepend the CLS tokens to the patch embeddings.
    cls_tokens_broadcasted = jnp.broadcast_to(
        self.cls_tokens.value,
        (batch_size, self.num_cls_tokens, self.embedding_dim),
    )
    x = jnp.concatenate([cls_tokens_broadcasted, x], axis=1)

    # Add the mic positional embedding after the CLS tokens.
    x = x.at[:, self.num_cls_tokens :, :].add(mic_positional_embedding)
    x = self.sin_embedding_layer_frames(
        x, num_mics, num_frames * num_mics + self.num_cls_tokens
    )
    x = self.sin_embeddings(x)

    for block in self.transformer_block_list:
      x = block(x)

    # Use the CLS token for the DOA, distance and elevation predictions.
    x = self.dense_1(x[:, 0])
    x = nnx.relu(x)
    x = self.dense_2(x)
    x = nnx.relu(x)
    azimuth = self.dense_azimuth(x)
    dist = self.dense_dist(x)
    elevation = self.dense_elevation(x)
    return [nnx.softmax(azimuth), nnx.softmax(dist), nnx.softmax(elevation), x]


def mpe_modulation(
    r: float,
    theta: float,
    phi: float,
    embedding_dim: int = 256,
    alpha: float = 7.0,
    beta: float = 4.0,
    modulation_type: str = "phase_modulation",
) -> np.ndarray:
  """Phase or frequency modulation of a Microphone Positional Encoding (MPE).

  This is based on equations 2 and 3 of the source paper:
  "DNN-Based Geometry-Invariant DOA Estimation With Microphone Positional
  Encoding and Complexity Gradual Training",
  https://ieeexplore.ieee.org/abstract/document/11027482
  The function takes in the spherical coordinates of the microphone and returns
  the MPE. The paper proposes two approaches for the modulation, phase and
  frequency modulation. We implement both here.

  Args:
      r: Distance of the microphone from the origin (spherical coordinates).
      theta: Elevation of the microphone in radians (spherical coordinates).
      phi: Azimuth of the microphone in radians (spherical coordinates).
      embedding_dim: The latent feature size of the model.
      alpha: The amplitude scaling factor.
      beta: The frequency scaling factor.
      modulation_type: The type of modulation to use, either "phase_modulation"
        or "frequency_modulation".

  Returns:
      A NumPy array of shape (M,) representing the positional encoding.
  """
  # Eq. (2): Create the base vector v, uniformly sampled from [0, 1)
  if embedding_dim % 4 != 0:
    raise ValueError(
        f"embedding_dim must be divisible by 4, got {embedding_dim}"
    )
  v = (4 / embedding_dim) * np.arange(embedding_dim / 4)

  # Eq. (3): Calculate the four M/4-dimensional components
  match modulation_type:
    case "phase_modulation":
      elevation_cos = np.cos(2 * np.pi * beta * v + theta)
      elevation_sin = np.sin(2 * np.pi * beta * v + theta)
      azimuth_cos = np.cos(2 * np.pi * beta * v + phi)
      azimuth_sin = np.sin(2 * np.pi * beta * v + phi)
    case "frequency_modulation":
      elevation_cos = np.cos(theta * beta * v)
      elevation_sin = np.sin(theta * beta * v)
      azimuth_cos = np.cos(phi * beta * v)
      azimuth_sin = np.sin(phi * beta * v)
    case _:
      raise ValueError(f"Unsupported modulation type: {modulation_type}")

  # Concatenate the components to form the embedding_dim sized vector
  p_c = np.concatenate((elevation_cos, elevation_sin, azimuth_cos, azimuth_sin))

  # Apply amplitude scaling
  return alpha * r * p_c


def arbitrary_mic_geometry_embeddings(
    mics_coord_cartesian: np.ndarray,
    embedding_dim: int = 256,
    position_modulation_type: str = "phase_modulation",
) -> np.ndarray:
  """Calculates the Microphone Positional Encoding (MPE) for arbitrary mics.

  This function takes in the cartesian coordinates of the microphones and
  returns the MPE.

  Args:
      mics_coord_cartesian: A NumPy array of shape (num_mics, 3) representing
        the cartesian coordinates of the microphones.
      embedding_dim: The latent feature size of the model. Should be divisible
        by 4.
      position_modulation_type: The type of modulation to use, either
        "phase_modulation" or "frequency_modulation".

  Returns:
      A NumPy array of shape (num_mics, embedding_dim) representing the
      positional encoding for each mic.
  """
  num_mics = mics_coord_cartesian.shape[0]
  spherical_mics = convert_mics_to_spherical_coordinates(mics_coord_cartesian)
  pm_encoding = np.zeros((num_mics, embedding_dim))
  i = 0
  for mic in spherical_mics:
    pm_encoding[i] = mpe_modulation(
        r=mic[0],
        theta=mic[1],
        phi=mic[2],
        embedding_dim=embedding_dim,
        modulation_type=position_modulation_type,
    )
    i += 1

  return pm_encoding


def find_centroid_of_mics(
    mics_coord_cartesian: np.ndarray,
) -> tuple[float, float, float]:
  """Finds the centroid of the microphone array.

  Args:
    mics_coord_cartesian: A NumPy array of shape (num_mics, 3) representing the
      cartesian coordinates of the microphones.

  Returns:
    A tuple of the centroid coordinates (x, y, z).
  """
  centroid_x = np.mean(mics_coord_cartesian[:, 0])
  centroid_y = np.mean(mics_coord_cartesian[:, 1])
  centroid_z = np.mean(mics_coord_cartesian[:, 2])
  return centroid_x, centroid_y, centroid_z


def convert_mics_to_spherical_coordinates(receiver_loc) -> np.ndarray:
  """Converts the microphone cartesian coordinates to spherical coordinates.

  Args:
    receiver_loc: A NumPy array of shape (num_mics, 3) representing the
      cartesian coordinates of the microphones.

  Returns:
    A NumPy array of shape (num_mics, 3) representing the spherical coordinates
    (r, theta, phi). - distance, elevation, azimuth.
  """
  xc, yc, zc = find_centroid_of_mics(receiver_loc)
  num_mics = receiver_loc.shape[0]
  spherical_coordinates = np.zeros((num_mics, 3))

  for i in range(num_mics):
    mic_x = receiver_loc[i][0] - xc
    mic_y = receiver_loc[i][1] - yc
    mic_z = receiver_loc[i][2] - zc

    distance = np.sqrt(mic_x**2 + mic_y**2 + mic_z**2)
    theta = np.acos(mic_z / distance)  # elevation
    phi = np.arctan2(mic_y, mic_x)  # azimuth

    spherical_coordinates[i, 0] = distance
    spherical_coordinates[i, 1] = theta
    spherical_coordinates[i, 2] = phi

  return spherical_coordinates
