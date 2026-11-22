"""EEND-TA/EDA reimplementation from the linked original papers.

This is not an author checkpoint port. Unspecified implementation decisions are
serialized in ModelConfig and documented in docs/specs/beyond_der.md.
No positional encoding; CSV bypasses ONLY the convolution module.
"""
from dataclasses import asdict, dataclass
import torch
from torch import nn
import torch.nn.functional as F
from .losses import first_stop


@dataclass(frozen=True)
class ModelConfig:
    input_dim: int = 23
    dim: int = 256
    encoder_layers: int = 6
    heads: int = 4
    ff_dim: int = 1024
    conv_kernel: int = 15
    decoder_layers: int = 3
    max_speakers: int = 8
    dropout: float = 0.1  # implementation choice; target paper does not specify
    attractor: str = 'ta'
    combiner: str = 'amplitude'
    combiner_amplitude: float = 1.0  # EEND-TA Eq. 9, NOT loss alpha
    eda_summary_input: bool = True  # EEND limits Sec. 4.2
    eda_shuffle: bool = True
    eda_detach_existence_encoder: bool = True
    subsample_padding: tuple = (1, 2)  # explicit length convention
    upsample_padding: tuple = (1, 0)

    def __post_init__(self):
        # JSON represents tuples as lists; checkpoint compatibility must not
        # depend on whether the configuration came from JSON or Python.
        object.__setattr__(self, 'subsample_padding', tuple(self.subsample_padding))
        object.__setattr__(self, 'upsample_padding', tuple(self.upsample_padding))
        if self.dim % self.heads or self.conv_kernel % 2 != 1:
            raise ValueError('Invalid attention width/convolution kernel')
        if self.attractor not in ('ta', 'eda'):
            raise ValueError('Attractor must be ta or eda')
        if self.combiner not in ('amplitude', 'add', 'multiply'):
            raise ValueError('No summary-free substitute for conditioned TA')
        if self.subsample_padding not in ((1, 2), [1, 2]) or self.upsample_padding not in ((1, 0), [1, 0]):
            raise ValueError('This version implements the documented ceil/trim length convention')


class FeedForward(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(c.dim), nn.Linear(c.dim, c.ff_dim),
                                 nn.SiLU(), nn.Dropout(c.dropout),
                                 nn.Linear(c.ff_dim, c.dim), nn.Dropout(c.dropout))

    def forward(self, x):
        return self.net(x)


class Convolution(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c.dim)
        self.pointwise_in = nn.Conv1d(c.dim, 2*c.dim, 1)
        self.depthwise = nn.Conv1d(c.dim, c.dim, c.conv_kernel,
                                   padding=c.conv_kernel//2, groups=c.dim)
        self.batch_norm = nn.BatchNorm1d(c.dim)
        self.pointwise_out = nn.Conv1d(c.dim, c.dim, 1)
        self.dropout = nn.Dropout(c.dropout)

    def forward(self, x):
        x = self.norm(x).transpose(1, 2)
        x = F.glu(self.pointwise_in(x), dim=1)
        x = F.silu(self.batch_norm(self.depthwise(x)))
        return self.dropout(self.pointwise_out(x).transpose(1, 2))


class SummaryConformerBlock(nn.Module):
    """Conversation-summary paper Eq. 6, with no positional embeddings."""
    def __init__(self, c):
        super().__init__()
        self.ff1, self.ff2 = FeedForward(c), FeedForward(c)
        self.attn_norm = nn.LayerNorm(c.dim)
        self.attn = nn.MultiheadAttention(c.dim, c.heads, c.dropout, batch_first=True)
        self.attn_dropout = nn.Dropout(c.dropout)
        self.conv = Convolution(c)
        self.final_norm = nn.LayerNorm(c.dim)

    def forward(self, x):
        x = x + .5*self.ff1(x)
        z = self.attn_norm(x)
        x = x + self.attn_dropout(self.attn(z, z, z, need_weights=False)[0])
        summary, frames = x[:, :1], x[:, 1:]
        frames = frames + self.conv(frames)
        x = torch.cat((summary, frames), dim=1)
        return self.final_norm(x + .5*self.ff2(x))


class Encoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.subsample = nn.Sequential(
            nn.Conv1d(c.input_dim, c.dim, 3, stride=2, padding=c.subsample_padding[0]),
            nn.ReLU(), nn.Conv1d(c.dim, c.dim, 5, stride=5, padding=c.subsample_padding[1]),
            nn.ReLU())
        self.summary = nn.Parameter(torch.randn(1, 1, c.dim))
        self.blocks = nn.ModuleList(SummaryConformerBlock(c) for _ in range(c.encoder_layers))
        self.upsample = nn.Sequential(
            nn.ConvTranspose1d(c.dim, c.dim, 3, stride=2, padding=c.upsample_padding[0], output_padding=1),
            nn.BatchNorm1d(c.dim), nn.ReLU(),
            nn.ConvTranspose1d(c.dim, c.dim, 5, stride=5, padding=c.upsample_padding[1], output_padding=0),
            nn.BatchNorm1d(c.dim), nn.ReLU())

    def forward(self, features):
        t = features.shape[1]
        x = self.subsample(features.transpose(1, 2)).transpose(1, 2)
        x = torch.cat((self.summary.expand(x.shape[0], -1, -1), x), dim=1)
        for block in self.blocks:
            x = block(x)
        summary, encoded = x[:, 0], x[:, 1:]
        frames = self.upsample(encoded.transpose(1, 2)).transpose(1, 2)
        if frames.shape[1] < t:
            raise RuntimeError('Upsampling must cover every original feature frame')
        return encoded, frames[:, :t], summary


class TransformerAttractor(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.queries = nn.Parameter(torch.randn(c.max_speakers+1, c.dim))
        # PyTorch post-norm decoder exactly follows EEND-TA Eq. 10.
        self.blocks = nn.ModuleList(nn.TransformerDecoderLayer(
            c.dim, c.heads, c.ff_dim, c.dropout, activation='relu',
            batch_first=True, norm_first=False) for _ in range(c.decoder_layers))
        self.existence = nn.Linear(c.dim, 1)

    def forward(self, encoded, summary, **kwargs):
        if self.config.combiner == 'amplitude':
            x = self.config.combiner_amplitude*summary.sigmoid()[:, None]*self.queries[None]
        elif self.config.combiner == 'add':
            x = summary[:, None]+self.queries[None]
        else:
            x = summary[:, None]*self.queries[None]
        for block in self.blocks:
            x = block(x, encoded)
        return x, self.existence(x).squeeze(-1)


class EncoderDecoderAttractor(nn.Module):
    """Sequential LSTM EDA, optionally CSV-conditioned as in the cited recipe.

    Existence loss can backpropagate through EDA while detaching its input
    encoder, following the summary paper; it is NOT detached from EDA itself.
    A second EDA pass shares the exact frame permutation for this purpose.
    """
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.encoder = nn.LSTM(c.dim, c.dim, batch_first=True)
        self.decoder = nn.LSTM(c.dim, c.dim, batch_first=True)
        self.existence = nn.Linear(c.dim, 1)

    def _decode(self, encoded, summary):
        _, state = self.encoder(encoded)
        inputs = summary[:, None] if self.config.eda_summary_input else torch.zeros_like(summary[:, None])
        return self.decoder(inputs.expand(-1, self.config.max_speakers+1, -1).contiguous(), state)[0]

    def forward(self, encoded, summary, generator=None):
        if self.config.eda_shuffle:
            # CPU generator makes ordering reproducible on either device.
            order = torch.randperm(encoded.shape[1], generator=generator).to(encoded.device)
            encoded = encoded[:, order]
        a = self._decode(encoded, summary)
        exist_a = a
        if self.training and self.config.eda_detach_existence_encoder:
            exist_a = self._decode(encoded.detach(), summary.detach())
        return a, self.existence(exist_a).squeeze(-1)


class EEND(nn.Module):
    def __init__(self, config=ModelConfig()):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.attractor = TransformerAttractor(config) if config.attractor == 'ta' else EncoderDecoderAttractor(config)

    def forward(self, features, generator=None):
        """[B,T,23] -> activity[B,T,9], existence[B,9]; no padded frames."""
        if features.ndim != 3 or features.shape[-1] != self.config.input_dim or features.shape[1] < 11:
            raise ValueError('Expected unpadded [B,T>=11,23] features of equal true lengths')
        encoded, frames, summary = self.encoder(features)
        attractors, existence = self.attractor(encoded, summary, generator=generator)
        activity = frames @ F.normalize(attractors, dim=-1).transpose(1, 2)
        return dict(activity_logits=activity, existence_logits=existence,
                    attractors=attractors, frame_embeddings=frames,
                    encoded=encoded, summary=summary)

    def configuration(self):
        return asdict(self.config)


def decode_segments(output, duration, frame_shift=.01, activity_threshold=.5, existence_threshold=.5):
    """One recording, first-stop count. Never sort existences after inference."""
    logits, z = output['activity_logits'], output['existence_logits']
    if logits.shape[0] != 1 or z.shape[0] != 1:
        raise ValueError('Decode one whole recording to keep session speaker identity')
    count = first_stop(z[0], existence_threshold)
    active = (logits[0, :, :count].sigmoid() > activity_threshold).cpu()
    segments = []
    for s in range(count):
        edges = torch.diff(F.pad(active[:, s].to(torch.int8), (1, 1)))
        for a, b in zip(torch.where(edges == 1)[0], torch.where(edges == -1)[0]):
            start, end = min(float(a)*frame_shift, duration), min(float(b)*frame_shift, duration)
            if end > start:
                segments.append(dict(speaker=f'spk{s}', start=start, end=end))
    return count, sorted(segments, key=lambda x: (x['start'], x['speaker']))
