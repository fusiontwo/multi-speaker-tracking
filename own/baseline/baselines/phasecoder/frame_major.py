"""Paper microphone-to-patch alignment with the released weights, an explicit diagnostic profile."""
from flax import nnx
import jax.numpy as jnp


def microphone_tokens(geometry, frames):
    """Patch position t * C + c receives the coordinates of microphone c."""
    return jnp.tile(geometry, (1, frames, 1))


@nnx.jit
def eval_step(model, features, geometry):
    batch, frames, _, channels = features.shape
    microphones = channels // 2
    magnitude, phase = jnp.split(features, 2, axis=-1)
    patches = jnp.concatenate((magnitude, phase), axis=2).transpose(0, 1, 3, 2)
    x = model.proj_layer(patches.reshape(batch, frames * microphones, -1))
    geometry = jnp.reshape(geometry, (1, microphones, -1))
    x = x + microphone_tokens(geometry, frames)
    cls = jnp.broadcast_to(model.cls_tokens.value, (batch, model.num_cls_tokens, model.embedding_dim))
    x = jnp.concatenate((cls, x), axis=1)
    x = model.sin_embedding_layer_frames(x, microphones, x.shape[1])
    x = model.sin_embeddings(x)
    for block in model.transformer_block_list:
        x = block(x)
    embedding = nnx.relu(model.dense_2(nnx.relu(model.dense_1(x[:, 0]))))
    return (nnx.softmax(model.dense_azimuth(embedding)), nnx.softmax(model.dense_dist(embedding)),
            nnx.softmax(model.dense_elevation(embedding)), embedding)
