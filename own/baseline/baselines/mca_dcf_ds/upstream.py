"""Strict adapters to author NSD-MS2S and DCF-DS Conformer implementations.

The public single-channel checkpoint is not an MCA checkpoint. Its NSD portion
can be loaded separately, with all keys checked. The multi-channel Conformer is
constructed from official numerical code; its altered input/output dimensions
require original MC training. No single-channel weights are silently inflated.
"""
from pathlib import Path
import contextlib
import importlib
import sys
import torch
from torch import nn
from evaluation.io import digest
from .components import mc_features

ROOT = Path(__file__).resolve().parents[2]


def official_separator_class():
    root = ROOT/'vendor/dcf_ds/local_gb'
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.nnet.conformer').ConformerCSS


def load_predecessor_nsd(checkpoint, device='cuda'):
    if str(device) not in ('cuda', 'cuda:0'):
        raise ValueError('Unmodified author NSD has .cuda() calls; use CUDA device 0')
    root = ROOT/'vendor/nsd_ms2s'
    if str(root/'local') not in sys.path:
        sys.path.insert(0, str(root/'local'))
    cls = importlib.import_module('model_S2S_weight_input_DIM').MULTI_MAM_SE_S2S_model
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if set(('model','configs'))-ck.keys():
        raise ValueError('Unsupported author checkpoint')
    cfg = dict(ck['configs']); memories = []
    for key in ('embedding_path1','embedding_path2'):
        path = root/cfg[key]; cfg[key] = str(path)
        memories.append(dict(path=str(path), sha256=digest(path)))
    with contextlib.redirect_stdout(sys.stderr):
        model = cls(cfg)
    nsd = {k:v for k,v in ck['model'].items() if not k.startswith('css_model.')}
    model.load_state_dict(nsd, strict=True)
    return model.to(device), dict(checkpoint_sha256=digest(checkpoint),
        role='NSD tensors contained in public SC DCF-DS checkpoint; not the separately trained RTM NSD or an adapted MCA checkpoint',
        provenance_limit='Public DCF inference bypasses these NSD tensors and accepts external 10ms NSD probabilities, resized to 16ms separation frames; their standalone training history is not established',
        state_tensors=len(nsd), memories=memories, config=cfg)


class MCSeparator(nn.Module):
    """MCA Eqs. 6--7, official DCF Conformer with explicit MC dimensions."""
    def __init__(self, channels=7, speakers=4, n_fft=1024, reference=0, conformer_config=None):
        super().__init__()
        if channels < 2 or not 0 <= reference < channels or speakers not in (3,4):
            raise ValueError('Expected real multichannel input and paper 3/4 stream setting')
        self.channels, self.speakers, self.reference, self.n_fft = channels, speakers, reference, n_fft
        self.conformer_config = conformer_config or dict(attention_dim=512, attention_heads=4,
            linear_units=1024, num_blocks=18, kernel_size=33, dropout_rate=.1)
        # Width/depth inherited from the public SC state; not confirmed MC author config.
        self.network = official_separator_class()(in_features=(channels+speakers)*(n_fft//2+1),
            num_bins=n_fft//2+1, num_spks=speakers, num_nois=1, conformer_conf=self.conformer_config)

    def forward(self, stft, activity):
        # [B,C,T,F] and [B,S,T], no nearest-frame interpolation or fake microphones.
        if stft.ndim != 4 or stft.shape[1] != self.channels or stft.shape[-1] != self.n_fft//2+1:
            raise ValueError('STFT/config mismatch')
        if activity.shape != (stft.shape[0], self.speakers, stft.shape[2]):
            raise ValueError('Activity must be aligned to the exact STFT frame centres')
        stack = mc_features(stft, activity, self.reference)
        f = stack.permute(0,1,3,2).flatten(1,2)
        masks = torch.stack(self.network(f), dim=1)  # B,S+1,F,T
        return dict(speech_masks=masks[:,:self.speakers], noise_mask=masks[:,self.speakers])


def joint_loss(activity_probabilities, activity_targets, estimated_magnitudes, reference_magnitudes, diarization_weight):
    """MCA Eq. 5, explicit lambda; speaker streams must already be matched."""
    if activity_probabilities.shape != activity_targets.shape or estimated_magnitudes.shape != reference_magnitudes.shape:
        raise ValueError('Loss targets require aligned speaker/time/reference conventions')
    if diarization_weight < 0:
        raise ValueError('Negative loss weight')
    bce = torch.nn.functional.binary_cross_entropy(activity_probabilities, activity_targets)
    mae = torch.nn.functional.l1_loss(estimated_magnitudes, reference_magnitudes)
    return dict(bce=bce, mae=mae, total=diarization_weight*bce+mae)
