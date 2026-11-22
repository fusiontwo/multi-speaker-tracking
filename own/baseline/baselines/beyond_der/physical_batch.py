"""Simultaneous batch statistics over unpadded frames, with recording-local attention."""
import torch
from torch import nn
from torch.nn import functional as F


def normalize_batch(norm, tensors):
    lengths = [x.size(2) for x in tensors]
    return norm(torch.cat(tensors, dim=2)).split(lengths, dim=2)


def forward_recordings(model, features, generator=None):
    """Return native EEND output dictionaries for variable true durations."""
    if not features or any(x.ndim != 2 or x.shape[0] < 11 or
                           x.shape[1] != model.config.input_dim for x in features):
        raise ValueError('Expected a batch of unpadded [time,feature] tensors')
    encoder = model.encoder
    encoded = [encoder.subsample(x.T[None]).transpose(1, 2) for x in features]
    encoded = [torch.cat([encoder.summary, x], dim=1) for x in encoded]
    for block in encoder.blocks:
        states = []
        for x in encoded:
            x = x + .5 * block.ff1(x)
            z = block.attn_norm(x)
            states.append(x + block.attn_dropout(block.attn(z, z, z, need_weights=False)[0]))
        conv = block.conv
        mid = [conv.depthwise(F.glu(conv.pointwise_in(conv.norm(s[:, 1:]).transpose(1, 2)), dim=1))
               for s in states]
        encoded = []
        for s, v in zip(states, normalize_batch(conv.batch_norm, mid), strict=True):
            frames = s[:, 1:] + conv.dropout(conv.pointwise_out(F.silu(v)).transpose(1, 2))
            x = torch.cat([s[:, :1], frames], dim=1)
            encoded.append(block.final_norm(x + .5 * block.ff2(x)))
    frames = [x[:, 1:].transpose(1, 2) for x in encoded]
    for layer in encoder.upsample:
        frames = normalize_batch(layer, frames) if isinstance(layer, nn.BatchNorm1d) else [layer(x) for x in frames]
    results = []
    for feature, x, up in zip(features, encoded, frames, strict=True):
        f = up.transpose(1, 2)[:, :len(feature)]
        if f.size(1) != len(feature):
            raise ValueError('Upsampling lost frames')
        summary, memory = x[:, 0], x[:, 1:]
        a, z = model.attractor(memory, summary, generator=generator)
        results.append(dict(activity_logits=f @ F.normalize(a, dim=-1).transpose(1, 2),
                            existence_logits=z, attractors=a, frame_embeddings=f, encoded=memory, summary=summary))
    return results
