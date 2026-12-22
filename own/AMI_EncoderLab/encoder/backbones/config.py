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

"""Hyperparameters for training a localizer model."""

import dataclasses


@dataclasses.dataclass(frozen=True)
class SpatialConfig:
  """Hyperparameters for training a localizer model.

  Attributes:
    num_output_azimuths: Number of azimuths to predict: angle classes + class
      for no source detected.
    num_output_distance: Number of distance labels to predict.
    num_output_elevation: Number of elevations to predict.
    num_frames: Number of STFT frames in each inference.
    window_size: STFT window size.
    hop_size: STFT hop size.
    transformer_embed_dim: The embedding size for each token in transformer.
    transformer_num_heads: The number of attention heads in transformer.
    transformer_ff_dim: Hidden layer size in the feed-forward network in
      transformer.
    transformer_num_blocks: Number of transformer blocks.
    transformer_num_cls_tokens: Number of CLS tokens in transformer. Right now
      we use CLS tokens for azimuth, distance, and elevation predictions.
  """

  num_output_azimuths: int = 38
  num_output_distance: int = 13
  num_output_elevation: int = 18
  num_frames: int = 33
  window_size: int = 256
  hop_size: int = 128

  # Transformer params
  transformer_embed_dim: int = 256
  transformer_num_heads: int = 4
  transformer_ff_dim: int = 256
  transformer_num_blocks: int = 5
  transformer_num_cls_tokens: int = 1
