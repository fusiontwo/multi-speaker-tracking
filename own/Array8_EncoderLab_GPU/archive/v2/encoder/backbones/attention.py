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

"""Self-attention blocks for spatial audio."""

from flax import nnx
import jax.numpy as jnp


class TransformerSelfAttentionBlock(nnx.Module):
  """A single Transformer block.

  The input and output shapes are identical: (batch_size, num_tokens, embed_dim)

  Attributes:
      embed_dim (int): Embedding dimensionality.
      num_heads (int): Number of attention heads. Each will have the same
        dimensionality as the embedding dimensionality.
      ff_dim (int): Dimensionality of the feed-forward network.
      rate (float): Dropout rate. Defaults to 0.0.
      rngs: A Flax NNX stream of JAX PRNG keys.
  """

  def __init__(
      self,
      embed_dim: int,
      num_heads: int,
      ff_dim: int,
      rngs: nnx.Rngs,
      rate: float = 0.0,
  ):
    self.attention = nnx.MultiHeadAttention(
        num_heads=num_heads,
        in_features=embed_dim,
        qkv_features=embed_dim * num_heads,  # qkv size is total for all heads.
        decode=False,
        dropout_rate=rate,
        rngs=rngs,
    )
    self.dense_1 = nnx.Linear(
        in_features=embed_dim, out_features=ff_dim, rngs=rngs
    )
    self.dense_2 = nnx.Linear(
        in_features=ff_dim, out_features=embed_dim, rngs=rngs
    )

    self.layer_norm_1 = nnx.LayerNorm(
        num_features=embed_dim, epsilon=1e-6, rngs=rngs
    )
    self.layer_norm_2 = nnx.LayerNorm(
        num_features=embed_dim, epsilon=1e-6, rngs=rngs
    )

  def __call__(self, inputs: jnp.ndarray) -> jnp.ndarray:
    # Apply Multi-Head Attention.
    x = self.attention(inputs)
    x_norm_1 = self.layer_norm_1(inputs + x)
    x = self.dense_1(x_norm_1)
    x = nnx.relu(x)
    x = self.dense_2(x)
    x = self.layer_norm_2(x_norm_1 + x)
    return x
