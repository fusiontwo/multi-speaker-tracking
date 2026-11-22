"""Full official SpatialNet with the paper's 16 kHz LibriCSS dimensions.

The published kernel order is explicit; the archived default 8 kHz YAML remains
unchanged. Optional activation recomputation preserves whole-batch operations.
"""
from .runtime import activate
activate()

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from models.arch.SpatialNet import SpatialNet
from models.io.stft import STFT
from models.io.norm import Norm
from models.io.loss import Loss, neg_sa_sdr


def paper_config(size='small', checkpoint_layers=False):
    if size not in ('small', 'large'):
        raise ValueError('Use an original full small or large architecture')
    large = size == 'large'
    return dict(sample_rate=16000, channels=list(range(7)), reference=0,
        architecture=dict(dim_input=14, dim_output=4, num_layers=12 if large else 8,
            encoder_kernel_size=5, dim_hidden=192 if large else 96,
            dim_ffn=384 if large else 192, num_heads=4, dropout=[0, 0, 0],
            kernel_size=[3, 5], conv_groups=[8, 8],
            norms=['LN', 'LN', 'GN', 'LN', 'LN', 'LN'],
            dim_squeeze=16 if large else 8, num_freqs=257, full_share=0),
        stft=dict(n_fft=512, n_hop=256, win_len=512), norm=dict(mode='frequency'),
        checkpoint_layers=checkpoint_layers,
        reconstruction_choices=['frequency normalization follows released YAML; task-specific saved config unavailable',
            'constructor kernel order is frequency/time: [3,5] follows paper; released default [5,3] remains a separate profile'],
        upstream_commit='cc42fc8ad2e6642c09b8f4169a85b4766dc22b7e')


class SpatialSystem(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        channels = config['channels']
        if len(set(channels)) != len(channels) or config['reference'] not in channels:
            raise ValueError('Invalid physical channels/reference')
        if config['architecture']['dim_input'] != 2 * len(channels):
            raise ValueError('Architecture and channel contract disagree')
        if config['architecture']['num_freqs'] != config['stft']['n_fft'] // 2 + 1:
            raise ValueError('Frequency projection and STFT disagree')
        self.arch = SpatialNet(**config['architecture'])
        self.stft = STFT(**config['stft'])
        self.norm = Norm(**config['norm'])
        self.loss = Loss(loss_func=neg_sa_sdr, pit=True)

    def spectra(self, audio):
        if audio.ndim != 3 or audio.shape[1] <= max(self.config['channels']):
            raise ValueError('Expected synchronized [batch,physical channel,sample]')
        if not torch.isfinite(audio).all():
            raise ValueError('Nonfinite input')
        spectrum, length = self.stft.stft(audio[:, self.config['channels']])
        spectrum, norm = self.norm.norm(spectrum,
            ref_channel=self.config['channels'].index(self.config['reference']))
        spectrum = spectrum.permute(0, 2, 3, 1)
        b, f, t, c = spectrum.shape
        features = torch.view_as_real(spectrum).reshape(b, f, t, 2 * c)
        return features, norm, length

    def forward(self, audio, return_representation=False):
        features, norm, length = self.spectra(audio)
        recompute = self.config['checkpoint_layers'] and self.training and torch.is_grad_enabled()
        if not recompute and not return_representation:
            result = self.arch(features)
            representation = None
        else:
            b, f, t, c = features.shape
            x = self.arch.encoder(features.reshape(b*f, t, c).permute(0, 2, 1)).permute(0, 2, 1)
            x = x.reshape(b, f, t, -1)
            for layer in self.arch.layers:
                layer.need_weights = False
                def apply_layer(value, layer=layer):
                    return layer(value)[0]
                x = checkpoint(apply_layer, x, use_reentrant=False) if recompute else apply_layer(x)
            representation = x
            result = self.arch.decoder(x).contiguous()
        b, f, t, _ = result.shape
        result = torch.view_as_complex(result.float().reshape(b, f, t, -1, 2)).permute(0, 3, 1, 2)
        output = self.stft.istft(self.norm.inorm(result, norm), length)
        return (output, representation) if return_representation else output

    def supervised_loss(self, mixture, targets):
        # Targets are aligned direct-path images at the physical reference mic.
        estimate = self(mixture)
        if targets.shape != estimate.shape or not torch.isfinite(targets).all():
            raise ValueError('Expected aligned [batch,source,sample] reference images')
        if torch.any(targets.square().sum((-1, -2)) == 0):
            raise ValueError('An entirely silent example has undefined SA-SDR')
        loss, permutation, _ = self.loss(estimate, targets, reorder=False)
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite original PIT SA-SDR')
        return loss, permutation


def load_trained(path, device='cpu', allow_contract=False):
    saved = torch.load(path, map_location='cpu', weights_only=True)
    if saved.get('kind') not in ('spatialnet_supervised_epoch', 'spatialnet_averaged'):
        if not (allow_contract and saved.get('kind') == 'spatialnet_supervised_contract'):
            raise ValueError('Trained SpatialNet checkpoint with explicit provenance required')
    model = SpatialSystem(saved['config'])
    model.load_state_dict(saved['state_dict'], strict=True)
    return model.to(device), saved
