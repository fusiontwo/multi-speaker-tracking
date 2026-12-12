"""Give the real-valued Nyquist coefficient its unique nonnegative phase convention."""

import jax.numpy as jnp


def canonical(features):
    channels = features.shape[-1] // 2
    phase = features[:, :, -1, channels:]
    return features.at[:, :, -1, channels:].set(jnp.abs(phase))
