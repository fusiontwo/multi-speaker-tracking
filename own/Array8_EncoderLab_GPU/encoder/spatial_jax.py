# Copyright 2026 Google LLC. Apache-2.0, see licenses/LICENSE-Apache-2.0.txt.
# Adapted from google-deepmind/phasecoder @ 7db2e47, phasecoder_model.py,
# model_transformer.py and utils.py. Changes: streaming slice, NPZ import, trace.
"""공식 JAX/NNX 객체의 가중치를 그대로 호출하면서 중간 텐서를 보여 준다."""

import hashlib
from collections import OrderedDict

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from tools.paths import SPATIAL_WEIGHTS
from tools.trace_io import Trace

from .backbones import (
    SpatialBackbone,
    SpatialConfig,
    arbitrary_mic_geometry_embeddings,
)


def load_model():
    with SPATIAL_WEIGHTS.open("rb") as weights_file:
        digest = hashlib.file_digest(weights_file, "sha256").hexdigest()
    if digest != "b2db14d81d5fb495b8d9d1a120d892e32a89d8f11d35f0c32e3270ca7b59236f":
        raise ValueError("공간 인코더 가중치의 체크섬이 일치하지 않습니다.")
    model = SpatialBackbone(rngs=nnx.Rngs(params=0), hparams=SpatialConfig())
    with np.load(SPATIAL_WEIGHTS, allow_pickle=False) as weights:
        if len(weights.files) != 95:
            raise ValueError("Incomplete spatial checkpoint")
        for key in weights.files:
            node = model
            for part in key.split(".")[:-1]:
                node = node[int(part)] if part.isdigit() else getattr(node, part)
            value = weights[key]
            if node.get_value().shape != value.shape:
                raise ValueError(key)
            node.set_value(jnp.asarray(value))
    return model


def patch_features(wave, trace):
    # 공식 JAX STFT 함수의 기본 경계 패딩. 4,000개 안의 데이터만 사용한다.
    rear = jnp.moveaxis(wave, 1, -1)
    _, _, bins = jax.scipy.signal.stft(rear, nperseg=256, noverlap=128, nfft=256)
    trace("spatial.stft", rear, bins, "B,C,S → B,C,F,T")
    mag = trace("spatial.magnitude", bins, jnp.abs(bins), "B,C,F,T")
    phase = trace("spatial.phase_rad", bins, jnp.angle(bins), "B,C,F,T")
    packed = jnp.concatenate([mag.swapaxes(1, -1), phase.swapaxes(1, -1)], axis=-1)
    trace("spatial.mag_phase", bins, packed, "B,T,F,2C = [magnitude, phase]")
    return packed


def block_forward(block, x, i, trace, ops):
    key = f"spatial.block{i:02d}"

    def op(name, a, b):
        return trace(key + "." + name, a, b, "B,L,D", op=True)

    if ops:
        for name in ("query", "key", "value"):
            trace(
                key + "." + name,
                x,
                getattr(block.attention, name)(x),
                "B,L,heads,head_dim",
                op=True,
            )
    att = op("attention", x, block.attention(x))
    mix = op("residual1", x, x + att)
    h = op("norm1", mix, block.layer_norm_1(mix))
    f = op("fc1", h, block.dense_1(h))
    f = op("relu", f, nnx.relu(f))
    f = op("fc2", f, block.dense_2(f))
    mix = op("residual2", h, h + f)
    out = op("norm2", mix, block.layer_norm_2(mix))
    return trace(key, x, out, "B,L,D · CLS + T*C patches")


class SpatialEncoder:
    def __init__(self, xyz):
        self.model = load_model()
        self.forward = jax.jit(self._encode, static_argnames=("ops",))
        # Skip transfer of intermediate layer tensors on non-traced chunks.
        self.fast = jax.jit(lambda wave: self._encode(wave, False)[0])
        self.xyz = xyz
        self.mic_embedding = jnp.asarray(
            arbitrary_mic_geometry_embeddings(xyz), dtype=jnp.float32
        )[None]

    def step(self, chunk, trace=None):
        trace = trace or Trace(active=False)
        # 250 ms 창 = 직전 10 ms + 새로운 240 ms. 시작 시 왼쪽만 0으로 채운다.
        wave = jnp.asarray(np.concatenate([chunk.past[:, -160:], chunk.x], 1).T[None])
        trace("spatial.wave", chunk.x, wave, "C,S → B,S,C")
        if not trace.active:
            return np.asarray(self.fast(wave))
        embedding, layers = self.forward(wave, ops=trace.detail == "ops")
        for (name, axes), (x, y) in layers.items():
            trace(name, x, y, axes)
        return np.asarray(embedding)

    def _encode(self, wave, ops):
        # JIT 내부에서는 텐서만 모으고 콘솔 출력은 step에서 처리한다.
        layers = OrderedDict()

        def trace(name, x, y, axes, op=False):
            if not op or ops:
                layers[name, axes] = x, y
            return y

        model = self.model
        packed = patch_features(wave, trace)
        batch, frames, bins, channels_twice = packed.shape
        mics = channels_twice // 2
        mags, phases = jnp.split(packed, 2, axis=3)
        patches = (
            jnp.concatenate([mags, phases], axis=2)
            .transpose(0, 1, 3, 2)
            .reshape(batch, frames * mics, 2 * bins)
        )
        trace(
            "spatial.patches",
            packed,
            patches,
            "B,T*C,258 · [129 magnitudes, 129 angles]",
        )
        x = trace("spatial.projection", patches, model.proj_layer(patches), "B,L,256")
        cls = jnp.broadcast_to(
            model.cls_tokens.get_value(),
            (batch, model.num_cls_tokens, model.embedding_dim),
        )
        x = trace("spatial.prepend_cls", x, jnp.concatenate([cls, x], 1), "B,L+1,D")
        trace("spatial.xyz", self.xyz, self.mic_embedding, "C,3 → B,C,D")
        # 공식 모델과 같은 순서로 마이크 위치를 반복한다.
        positions = jnp.repeat(self.mic_embedding, frames, axis=1)
        trace("spatial.repeat_mic", self.mic_embedding, positions, "B,C*T,D", op=True)
        x = trace(
            "spatial.add_mic",
            x,
            x.at[:, model.num_cls_tokens :, :].add(positions),
            "B,L+1,D",
        )
        x = trace(
            "spatial.add_frame",
            x,
            model.sin_embedding_layer_frames(
                x, mics, frames * mics + model.num_cls_tokens
            ),
            "B,L+1,D",
        )
        x = trace("spatial.add_sequence", x, model.sin_embeddings(x), "B,L+1,D")
        for i, block in enumerate(model.transformer_block_list, 1):
            x = block_forward(block, x, i, trace, ops)
        summary = trace("spatial.cls", x, x[:, 0], "B,256 · CLS only")
        for i, layer in enumerate([model.dense_1, model.dense_2], 1):
            h = trace(f"spatial.dense{i}", summary, layer(summary), "B,256")
            summary = trace(f"spatial.relu{i}", h, nnx.relu(h), "B,256")
        for name, layer in [
            ("azimuth", model.dense_azimuth),
            ("distance", model.dense_dist),
            ("elevation", model.dense_elevation),
        ]:
            score = trace(
                "spatial." + name + ".logits", summary, layer(summary), "B,classes"
            )
            trace(
                "spatial." + name,
                score,
                nnx.softmax(score),
                "softmax · class probability",
            )
        trace("spatial.embedding", x[:, 0], summary, "B,256 · segment")
        return summary, layers
