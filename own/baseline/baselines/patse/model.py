"""Connected PATSE paper reconstruction with explicit unpublished choices.

The original TIGER encoder and FFI separator are used without replacing blocks.
This is not author code, and loading TIGER does not yield trained PATSE weights.
"""
from dataclasses import asdict, dataclass
import itertools

import torch
from torch import nn

from .components import ConvMCFF, SpatialConditioner, pair_features
from .tiger_backbone import load_backbone


@dataclass(frozen=True)
class ReconstructionConfig:
    spatial_layers: int = 2
    spatial_heads: int = 4
    spatial_ff_multiplier: int = 4
    spatial_dropout: float = 0.1
    spatial_activation_checkpointing: bool = True
    separator_activation_checkpointing: bool = True
    mcff_hidden: int = 128
    mcff_transform: int = 128
    mcff_transform_kernels: tuple = ((1, 1), (1, 1))
    mcff_fusion_kernel: tuple = (1, 1)
    reference_channel: int = 0
    pair_aggregation: str = 'mean_after_per_pair_temporal_attention'
    target_decoder: str = 'single_complex_gated_mask_without_across_source_sum_constraint'


def phases_from_geometry(microphones, source_direction, frequencies, sound_speed):
    """Far-field TPD, Eq7 with each pair's relative angle.

    microphones [B,M,3] in metres and unit source_direction [B,3] MUST share
    the same Cartesian frame. Xi*conj(Xj) has positive phase for (ri-rj).u.
    No unknown array origin, channel order or global azimuth is inferred here.
    """
    if microphones.ndim != 3 or microphones.shape[-1] != 3 or microphones.shape[1] < 2:
        raise ValueError('Ordered [B,M,3] measured/simulated coordinates required')
    if source_direction.shape != (microphones.shape[0], 3):
        raise ValueError('One source direction per batch element required')
    if not torch.isfinite(microphones).all() or not torch.isfinite(source_direction).all():
        raise ValueError('Nonfinite geometry')
    if not torch.allclose(source_direction.norm(dim=-1), torch.ones_like(source_direction[:, 0]), atol=1e-5):
        raise ValueError('Explicit unit direction required')
    if sound_speed <= 0 or frequencies.ndim != 1 or not torch.isfinite(frequencies).all():
        raise ValueError('Invalid frequencies/sound speed')
    pairs = list(itertools.combinations(range(microphones.shape[1]), 2))
    projections = torch.stack([((microphones[:, i]-microphones[:, j])*source_direction).sum(-1)
                               for i, j in pairs], dim=1)
    return 2*torch.pi/sound_speed*projections[..., None]*frequencies


class SpatialEncoder(nn.Module):
    """All-pair IPD/PSF -> band projection -> stacked attention -> pair average.

    Per-band projection widths, temporal attention axis, depth, FFN, dropout,
    normalization and pair averaging are explicit reconstruction choices; the
    paper specifies only band split, stacked self-attention and aggregation.
    """
    def __init__(self, bands, feature_dim, config):
        super().__init__()
        if config.spatial_layers < 1 or feature_dim % config.spatial_heads:
            raise ValueError('Invalid attention dimensions')
        if config.pair_aggregation != 'mean_after_per_pair_temporal_attention':
            raise ValueError('Unsupported aggregation; do not silently change profile')
        self.bands = list(bands)
        self.activation_checkpointing = config.spatial_activation_checkpointing
        self.projections = nn.ModuleList([nn.Linear(4*width, feature_dim) for width in bands])
        # Separate layer construction avoids cloned-identical attention weights.
        self.attention = nn.ModuleList([nn.Sequential(*[
            nn.TransformerEncoderLayer(feature_dim, config.spatial_heads,
                feature_dim*config.spatial_ff_multiplier, config.spatial_dropout,
                batch_first=True, norm_first=True) for _ in range(config.spatial_layers)]) for _ in bands])

    def forward(self, spectra, target_phase):
        features = pair_features(spectra, target_phase)
        batch, pairs, frequencies, frames, _ = features.shape
        if frequencies != sum(self.bands):
            raise ValueError('Backbone/spatial band partition mismatch')
        result, offset = [], 0
        for width, projection, layers in zip(self.bands, self.projections, self.attention):
            band = features[:, :, offset:offset+width].permute(0, 1, 3, 2, 4)
            tokens = band.reshape(batch*pairs, frames, width*4)
            def refine(value, projection=projection, layers=layers):
                return layers(projection(value)).reshape(batch, pairs, frames, -1).mean(1)
            if self.training and self.activation_checkpointing:
                from torch.utils.checkpoint import checkpoint
                refined = checkpoint(refine, tokens, use_reentrant=False, preserve_rng_state=True)
            else:
                refined = refine(tokens)
            result.append(refined)
            offset += width
        return torch.stack(result, dim=1)  # B,K,T,N


class PATSE(nn.Module):
    def __init__(self, backbone, config=ReconstructionConfig()):
        super().__init__()
        if config.target_decoder != 'single_complex_gated_mask_without_across_source_sum_constraint':
            raise ValueError('Explicit single-target decoder contract required')
        self.config = config
        self.sample_rate, self.win, self.hop = backbone.sample_rate, backbone.win, backbone.stride
        self.bands, self.feature_dim = list(map(int, backbone.band_width)), backbone.feature_dim
        self.audio_encoder = backbone.BN
        self.separator = backbone.separator
        self.mcff = ConvMCFF(self.feature_dim, config.mcff_transform, config.mcff_hidden,
                             config.mcff_transform_kernels, config.mcff_fusion_kernel)
        self.spatial_encoder = SpatialEncoder(self.bands, self.feature_dim, config)
        self.conditioner = SpatialConditioner(nn.Linear(self.feature_dim, self.feature_dim),
                                               nn.Linear(self.feature_dim, self.feature_dim))
        # Retain TIGER PReLU -> gated complex mask topology. Its sum-to-one
        # across sources MUST be removed for one target: S=1 otherwise forces
        # real=1, imag=0 and returns the mixture for every requested direction.
        self.decoder = nn.ModuleList([nn.Sequential(nn.PReLU(), nn.Conv1d(self.feature_dim, 4*w, 1))
                                      for w in self.bands])

    def configuration(self):
        return dict(reconstruction=asdict(self.config), sample_rate=self.sample_rate,
                    stft_window=self.win, stft_hop=self.hop, bands=self.bands, feature_dim=self.feature_dim)

    def forward(self, waveform, target_phase):
        if waveform.ndim != 3 or waveform.shape[1] < 2 or waveform.shape[-1] <= self.win//2:
            raise ValueError('Expected synchronized [B,M,samples], M>=2, sufficient STFT length')
        batch, channels, samples = waveform.shape
        if not 0 <= self.config.reference_channel < channels:
            raise ValueError('Reference channel is outside the original ordered input')
        if not torch.isfinite(waveform).all() or not torch.isfinite(target_phase).all():
            raise ValueError('Nonfinite waveform/target phase')
        window = torch.hann_window(self.win, device=waveform.device, dtype=waveform.dtype)
        spec = torch.stft(waveform.reshape(batch*channels, samples), self.win, self.hop,
                          window=window, return_complex=True)
        frames = spec.shape[-1]
        real_imag = torch.stack([spec.real, spec.imag], dim=1)
        encoded, offset = [], 0
        for width, encoder in zip(self.bands, self.audio_encoder):
            band = real_imag[:, :, offset:offset+width].reshape(batch*channels, 2*width, frames)
            encoded.append(encoder(band).reshape(batch, channels, self.feature_dim, frames))
            offset += width
        z = torch.stack(encoded, dim=2).permute(0, 1, 2, 4, 3)  # B,M,K,T,N
        fused = self.mcff(z)
        multichannel_spec = spec.reshape(batch, channels, sum(self.bands), frames)
        spatial = self.spatial_encoder(multichannel_spec, target_phase)
        conditioned = self.conditioner(fused, spatial).permute(0, 1, 3, 2).contiguous()
        if self.training and self.config.separator_activation_checkpointing:
            separated = checkpointed_tiger_separator(self.separator, conditioned)
        else:
            separated = self.separator(conditioned)
        reference = multichannel_spec[:, self.config.reference_channel]
        reconstructed, offset = [], 0
        for index, (width, decoder) in enumerate(zip(self.bands, self.decoder)):
            values = decoder(separated[:, index]).reshape(batch, 2, 2, width, frames)
            mask = values[:, 0]*values[:, 1].sigmoid()
            complex_mask = torch.complex(mask[:, 0], mask[:, 1])
            reconstructed.append(complex_mask*reference[:, offset:offset+width])
            offset += width
        output_spec = torch.cat(reconstructed, dim=1)
        return torch.istft(output_spec, self.win, self.hop, window=window, length=samples)


def checkpointed_tiger_separator(separator, features):
    """Original Recurrent.forward operation order, checkpointing each full FFI.

    All actual frequency/time operators are called from the unmodified vendor
    module. No block, iteration, precision or gradient is omitted.
    """
    from torch.utils.checkpoint import checkpoint
    batch, bands, width, frames = features.shape
    x = features.permute(0, 2, 1, 3).contiguous()
    mixture = x.clone()
    def step(value):
        return separator.freq_time_process(value, batch, bands, width, frames)
    for iteration in range(separator.iter):
        if iteration:
            x = separator.concat_block(mixture+x)
        x = checkpoint(step, x, use_reentrant=False, preserve_rng_state=True)
    return x.permute(0, 2, 1, 3).contiguous()


def pretrained_backbone_model(directory='checkpoints/tiger', device='cpu', config=ReconstructionConfig()):
    backbone, evidence = load_backbone(directory, 'cpu')
    model = PATSE(backbone, config).to(device).train()
    evidence = dict(evidence, status='TIGER_encoder_separator_initialized_PATSE_extensions_untrained',
                    reused_modules=['BN', 'separator'], discarded_modules=['two_source_mask_head'],
                    new_modules=['mcff', 'spatial_encoder', 'conditioner', 'single_target_decoder'],
                    reconstruction=model.configuration(), original_PATSE_weights=False)
    return model, evidence
