"""Nemotron 16 GB compatibility patch: the card's feature-extraction batch composition (max_batch_dur 36000) with shorter
tensor lifetimes. Lives outside the official tree; nothing under src/nemotron or the installed nemo package is edited.

Why: with the card's default max_batch_dur the first AMI sub-batch (12 meetings) goes through one batched torch.stft.
torch/functional.py keeps the centre-padded copy alive while ATen holds the windowed frames (6.80 GiB) and the complex output
(6.83 GiB), and the callers keep the GPU audio batch (2.83 GiB), the pre-emphasised copy (2.13 GiB) and the time mask (0.53 GiB):
21.5 GiB in all (research_baseline/deep-search-20261201/nemotron.json). The two FFT tensors alone are 13.6 GiB and fit.

Version 2 (2026-12-02 02:44 KST): v1 ran out of memory on the 12-meeting AMI sub-batch at |X|^2 (complex 6.83 + temporary
6.83 + sum 3.42 GiB, after the FFT itself had fit); v2 computes |X|^2 summed over (re, im) one batch row at a time into the
official output layout and frees the complex spectrum before sqrt (_lean_power_sum).

Version 3 (2026-12-02 05:49 KST): no computational change; the spy record is written only by a process that ran a patched
function (a torch._inductor compile-worker child, which imports this hook through PYTHONPATH, overwrote it with zeros in v2).

What changes (memory only; the same ATen operations run on the same tensors, shapes and devices, in the same order):
1. test_batch: the waveform batch stays in host memory instead of being moved to the GPU before forward (lengths and targets are
   moved as before).
2. process_signal / oom_safe_feature_extraction: unchanged logic and sub-batch boundaries; each sub-batch is handed to the
   preprocessor as a host tensor, and the featurizer moves it to the GPU itself.
3. FilterbankFeatures.forward (instance attribute; the class method is not what runs, features.py:429 binds it per instance):
   the official body, with the host->GPU move at the top, the time mask deleted after its last use, and torch.stft replaced by
   _lean_stft below, which performs torch/functional.py's centre padding and ATen's stft core (window zero-padded to n_fft,
   as_strided framing, window product, at::_fft_r2c, transpose) while dropping each input as soon as its successor exists.
Everything after the STFT is the official code verbatim. The patched functions count their calls (SPY), so a run proves that
the patched code ran; the official featurizer forward is wrapped with a counter as well, to prove it did not run in lean mode.

Equivalence is not assumed: tools/nemotron_lean_frontend_check.py compares features bitwise against the official path on
whole conditions (PROTOCOL.md, "Registered 2026-12-02 ...: Nemotron paper-faithful track").

Use: NEMO_HOOK_MAIN=nemotron_lean_frontend with NEMOTRON_LEAN=1 (sitecustomize of tools/nemo_managed.py) patches at import;
NEMOTRON_LEAN_SPY=<json> receives the counters at exit. The check tool imports the functions directly.
"""
import atexit
import hashlib
import json
import math
import os
import types

import torch
import torch.nn.functional as F

import nemo
from nemo.collections.asr.models import SortformerEncLabelModel
from nemo.collections.asr.parts.preprocessing import features as nemo_features
from nemo.collections.asr.parts.preprocessing.features import CONSTANT, normalize_batch, splice_frames
from nemo.utils import logging

# The official files the copied bodies come from (NeMo 9b3fd80, identical in src/nemotron and both installations).
OFFICIAL_SHA256 = {
    'nemo/collections/asr/parts/preprocessing/features.py': 'e6d88e90a19700e263b12f6783992d96c967b0ea71ac364594ced1ba86d46da1',
    'nemo/collections/asr/models/sortformer_diar_models.py': 'd50bb9448bec5cd8b35c18129e2c6a9ce0ac938ea3d7fea2a0668a540e4b6f16',
}
_NEMO_ROOT = os.path.dirname(os.path.dirname(nemo.__file__))
for _rel, _digest in OFFICIAL_SHA256.items():
    with open(os.path.join(_NEMO_ROOT, _rel), 'rb') as _stream:
        assert hashlib.sha256(_stream.read()).hexdigest() == _digest, f'{_rel} is not the NeMo 9b3fd80 file this patch copies'

SPY = dict(test_batch=0, process_signal=0, oom_safe_feature_extraction=0, featurizer_forward_lean=0, lean_stft=0, lean_power_sum=0,
           featurizer_forward_official=0, featurizer_installs=0, sub_batches=[], torch=torch.__version__,
           patch_sha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest())
OFFICIAL_TEST_BATCH = SortformerEncLabelModel.test_batch
OFFICIAL_PROCESS_SIGNAL = SortformerEncLabelModel.process_signal
OFFICIAL_OOM_SAFE = SortformerEncLabelModel.oom_safe_feature_extraction


def _peak_gib():
    return round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_initialized() else None


def _lean_stft(self, box):
    """torch.stft(x, n_fft, hop_length, win_length, center=True, window, return_complex=True, pad_mode='constant') as called by
    FilterbankFeatures.stft, with each intermediate released as soon as the next one exists. BOX holds the only reference."""
    SPY['lean_stft'] += 1
    x = box.pop()
    window = self.window.to(dtype=torch.float, device=x.device)  # FilterbankFeatures.stft
    n_fft, hop_length, win_length = self.n_fft, self.hop_length, self.win_length
    # torch/functional.py stft, center=True (identical in torch 2.11.0 and 2.12.0)
    signal_dim = x.dim()
    extended_shape = [1] * (3 - signal_dim) + list(x.size())
    pad = int(n_fft // 2)
    padded = F.pad(x.view(extended_shape), [pad, pad], 'constant')
    del x  # the pre-emphasised signal is no longer needed
    padded = padded.view(padded.shape[-signal_dim:])
    # ATen stft core (center handled above): window zero-padded to n_fft at the centre, frames by as_strided, window product,
    # one R2C FFT over the last dimension, then transpose to (batch, freq, frames).
    batch, length = padded.shape
    left = (n_fft - win_length) // 2
    window_ = torch.zeros(n_fft, dtype=window.dtype, device=window.device)
    window_.narrow(0, left, win_length).copy_(window)
    n_frames = 1 + (length - n_fft) // hop_length
    frames = padded.as_strided((batch, n_frames, n_fft), (padded.stride(0), hop_length * padded.stride(1), padded.stride(1)))
    frames = frames.mul(window_)
    del padded  # the centre-padded copy is no longer needed
    if torch.cuda.is_initialized() and frames.is_cuda:
        torch.cuda.empty_cache()  # memory only: return freed blocks before the FFT's output is allocated
    out = torch._fft_r2c(frames, [frames.dim() - 1], 0, True)  # fft_norm_mode::none, onesided
    SPY['sub_batches'].append(dict(fft_input_shape=list(frames.shape), fft_output_shape=list(out.shape), device=str(frames.device),
                                   peak_allocated_gib_after_fft=_peak_gib()))
    del frames
    return out.transpose(1, 2)


def _lean_power_sum(box):
    """torch.view_as_real(c).pow(2).sum(-1) for the complex STFT C in BOX (only reference), computed one batch row at a time
    into a tensor laid out as the official full-tensor reduction lays out its output (probed on a slice of C itself), so that
    sqrt, pow and the mel matmul afterwards see the same strides. Peak: C + output + one row's temporaries, instead of
    C + the full |.|^2 temporary (same size as C) + output (v1 ran out of memory there on the 12-meeting AMI sub-batch)."""
    SPY['lean_power_sum'] += 1
    c = box.pop()
    r = torch.view_as_real(c)
    probe = r[: min(2, r.shape[0]), :, : min(3, r.shape[2])].pow(2).sum(-1)
    order = sorted(range(probe.dim()), key=lambda d: (-probe.stride(d), d))  # outermost to innermost dimension
    out = torch.empty([r.shape[d] for d in order], dtype=probe.dtype, device=r.device).permute([order.index(d) for d in range(probe.dim())])
    assert all(out.stride(d) > 0 for d in range(out.dim())) and sorted(range(out.dim()), key=lambda d: (-out.stride(d), d)) == order
    SPY.setdefault('power_sum_layouts', []).append(dict(shape=list(out.shape), strides=list(out.stride()), probe_strides=list(probe.stride())))
    del probe
    for i in range(r.shape[0]):
        out[i : i + 1].copy_(r[i : i + 1].pow(2).sum(-1))
    del r, c
    if torch.cuda.is_initialized() and out.is_cuda:
        torch.cuda.empty_cache()  # memory only
    return out


def lean_featurizer_forward(self, x, seq_len, linear_spec=False):
    """FilterbankFeatures.forward of NeMo 9b3fd80 (features.py), memory changes marked LEAN."""
    SPY['featurizer_forward_lean'] += 1
    assert not self.training and not self.use_grads, 'the lean path is for evaluation only'
    if x.device != seq_len.device:  # LEAN: the host sub-batch is moved here, so no caller keeps a GPU copy
        x = x.to(seq_len.device)
    seq_len_time = seq_len
    seq_len_unfixed = self.get_seq_len(seq_len)
    # fix for seq_len = 0 for streaming; if size was 0, it is always padded to 1, and normalizer fails
    seq_len = torch.where(seq_len == 0, torch.zeros_like(seq_len_unfixed), seq_len_unfixed)

    if self.stft_pad_amount is not None:
        x = torch.nn.functional.pad(
            x.unsqueeze(1), (self.stft_pad_amount, self.stft_pad_amount), "constant"
        ).squeeze(1)

    # dither (only in training mode for eval determinism)
    if self.training and self.dither > 0:
        x += self.dither * torch.randn_like(x)

    # do preemphasis
    if self.preemph is not None:
        timemask = torch.arange(x.shape[1], device=x.device).unsqueeze(0) < seq_len_time.unsqueeze(1)
        x = torch.cat((x[:, 0].unsqueeze(1), x[:, 1:] - self.preemph * x[:, :-1]), dim=1)
        x = x.masked_fill(~timemask, 0.0)
        del timemask  # LEAN

    assert not self.snip_edges, 'the lean STFT covers the centred framing only (the checkpoint uses it)'
    assert not (self.exact_pad or self.snip_edges)  # FilterbankFeatures.stft: center = not (exact_pad or snip_edges) = True

    # disable autocast to get full range of stft values
    with torch.amp.autocast(x.device.type, enabled=False):
        box = [x]  # LEAN: _lean_stft holds the only reference
        del x
        x = _lean_stft(self, box)

    # torch stft returns complex tensor (of shape [B,N,T]); so convert to magnitude
    # guard is needed for sqrt if grads are passed through
    guard = 0 if not self.use_grads else CONSTANT
    box = [x]  # LEAN (v2): torch.view_as_real(x).pow(2).sum(-1) row by row into the official output layout, then the
    del x      # complex spectrum is freed; the sum of two squares is exact-order (a + b) whatever the chunking
    x = _lean_power_sum(box)
    x = torch.sqrt(x + guard)

    if self.training and self.nb_augmentation_prob > 0.0:
        for idx in range(x.shape[0]):
            if self._rng.random() < self.nb_augmentation_prob:
                x[idx, self._nb_max_fft_bin :, :] = 0.0

    # get power spectrum
    if self.mag_power != 1.0:
        x = x.pow(self.mag_power)

    # return plain spectrogram if required
    if linear_spec:
        return x, seq_len

    # disable autocast, otherwise it might be automatically casted to fp16
    # on fp16 compatible GPUs and get NaN values for input value of 65520
    with torch.amp.autocast(x.device.type, enabled=False):
        # dot with filterbank energies
        x = torch.matmul(self.fb.to(x.dtype), x)
    # log features if required
    if self.log:
        if self.log_zero_guard_type == "add":
            x = torch.log(x + self.log_zero_guard_value_fn(x))
        elif self.log_zero_guard_type == "clamp":
            x = torch.log(torch.clamp(x, min=self.log_zero_guard_value_fn(x)))
        else:
            raise ValueError("log_zero_guard_type was not understood")
        if self.log_base is not None:
            x = x * (1.0 / math.log(self.log_base))

    # frame splicing if required
    if self.frame_splicing > 1:
        x = splice_frames(x, self.frame_splicing)

    # normalize if required
    if self.norm is not None:
        x = self.norm(x, seq_len)
    elif self.normalize:
        x, _, _ = normalize_batch(x, seq_len, normalize_type=self.normalize)

    # mask to zero any values beyond seq_len in batch, pad to multiple of `pad_to` (for efficiency)
    max_len = x.size(-1)
    mask = torch.arange(max_len, device=x.device)
    mask = mask.repeat(x.size(0), 1) >= seq_len.unsqueeze(1)
    x = x.masked_fill(mask.unsqueeze(1).type(torch.bool).to(device=x.device), self.pad_value)
    del mask
    pad_to = self.pad_to
    if pad_to == "max":
        x = torch.nn.functional.pad(x, (0, self.max_length - x.size(-1)), value=self.pad_value)
    elif pad_to > 0:
        pad_amt = x.size(-1) % pad_to
        if pad_amt != 0:
            x = torch.nn.functional.pad(x, (0, pad_to - pad_amt), value=self.pad_value)
    return x, seq_len


def use_featurizer(featurizer, lean):
    """Point the featurizer instance's forward at the lean body (lean=True) or back at the official bound wrapper. The official
    bound wrapper is kept on first use and wrapped with a call counter."""
    if not hasattr(featurizer, '_official_forward'):
        official = featurizer.forward  # the torch.no_grad()-wrapped bound method set in __init__ (features.py:429)

        def counted_official(*args, **kwargs):
            SPY['featurizer_forward_official'] += 1
            return official(*args, **kwargs)

        featurizer._official_forward = counted_official
        featurizer._lean_forward = torch.no_grad()(types.MethodType(lean_featurizer_forward, featurizer))
        SPY['featurizer_installs'] += 1
    featurizer.forward = featurizer._lean_forward if lean else featurizer._official_forward


def lean_oom_safe_feature_extraction(self, input_signal, input_signal_length):
    """SortformerEncLabelModel.oom_safe_feature_extraction of NeMo 9b3fd80; INPUT_SIGNAL is the host batch (LEAN)."""
    SPY['oom_safe_feature_extraction'] += 1
    org_batch_size = input_signal.shape[0]
    sample_rate = self.preprocessor._cfg.sample_rate
    input_lengths = input_signal_length.detach().cpu().tolist()
    max_input_length = max(input_lengths)
    featurizer = self.preprocessor.featurizer
    max_feature_length = int(featurizer.get_seq_len(torch.tensor(max_input_length)).item()) + 1
    if featurizer.pad_to == "max":
        max_feature_length = int(featurizer.max_length)
    elif featurizer.pad_to > 0:
        max_feature_length = math.ceil(max_feature_length / featurizer.pad_to) * featurizer.pad_to

    processed_signal = None
    processed_signal_length = torch.empty(org_batch_size, dtype=torch.long, device=self.device)
    start_idx = 0
    warned_singleton_over_limit = False
    while start_idx < org_batch_size:
        end_idx = start_idx + 1
        local_max_length = input_lengths[start_idx]
        if local_max_length / sample_rate > self.max_batch_dur and not warned_singleton_over_limit:
            logging.warning(
                f"Encountered a recording of duration {local_max_length / sample_rate:.2f}s, which exceeds "
                f"max_batch_dur={self.max_batch_dur}s. Processing it alone; batch-axis splitting cannot "
                "reduce its feature-extraction memory."
            )
            warned_singleton_over_limit = True

        while end_idx < org_batch_size:
            candidate_max_length = max(local_max_length, input_lengths[end_idx])
            candidate_batch_size = end_idx - start_idx + 1
            if candidate_batch_size * candidate_max_length / sample_rate > self.max_batch_dur:
                break
            local_max_length = candidate_max_length
            end_idx += 1

        input_signal_div = input_signal[start_idx:end_idx, :local_max_length]  # LEAN: host view
        input_signal_length_div = input_signal_length[start_idx:end_idx]
        SPY['sub_batches'].append(dict(sub_batch=[start_idx, end_idx], samples=local_max_length))
        processed_signal_div, processed_signal_length_div = self.preprocessor(
            input_signal=input_signal_div, length=input_signal_length_div
        )
        if processed_signal is None:
            output_dtype = processed_signal_div.dtype if self.training else self.dtype
            processed_signal = torch.full(
                (org_batch_size, processed_signal_div.shape[1], max_feature_length),
                featurizer.pad_value,
                dtype=output_dtype,
                device=self.device,
            )
        processed_signal[start_idx:end_idx, :, : processed_signal_div.shape[-1]].copy_(processed_signal_div)
        processed_signal_length[start_idx:end_idx].copy_(processed_signal_length_div)
        start_idx = end_idx
        del input_signal_div, input_signal_length_div, processed_signal_div, processed_signal_length_div
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()  # LEAN, memory only

    return processed_signal, processed_signal_length


def lean_process_signal(self, audio_signal, audio_signal_length):
    """SortformerEncLabelModel.process_signal of NeMo 9b3fd80; the waveform stays on the host (LEAN)."""
    SPY['process_signal'] += 1
    use_featurizer(self.preprocessor.featurizer, lean=True)
    batch_total_dur = audio_signal.shape[0] * audio_signal.shape[1] / self.preprocessor._cfg.sample_rate
    audio_signal = audio_signal.cpu()  # LEAN (the official line moves it to self.device)
    audio_signal_length = audio_signal_length.to(self.device)
    if not self.streaming_mode:
        raise RuntimeError('the lean path covers streaming mode only (offline mode peak-normalises the batch on the GPU)')

    if self.max_batch_dur > 0 and self.max_batch_dur < batch_total_dur:
        processed_signal, processed_signal_length = lean_oom_safe_feature_extraction(
            self, input_signal=audio_signal, input_signal_length=audio_signal_length
        )
    else:
        SPY['sub_batches'].append(dict(sub_batch=[0, int(audio_signal.shape[0])], samples=int(audio_signal.shape[1]), unsplit=True))
        processed_signal, processed_signal_length = self.preprocessor(
            input_signal=audio_signal, length=audio_signal_length
        )
    return processed_signal, processed_signal_length


def lean_test_batch(self):
    """SortformerEncLabelModel.test_batch of NeMo 9b3fd80; the waveform batch is not moved to the GPU here (LEAN)."""
    SPY['test_batch'] += 1
    from tqdm import tqdm
    (
        self.preds_total_list,
        self.batch_f1_accs_list,
        self.batch_precision_list,
        self.batch_recall_list,
        self.batch_f1_accs_ats_list,
    ) = ([], [], [], [], [])

    with torch.no_grad():
        for batch_idx, batch in enumerate(tqdm(self._test_dl)):
            audio_signal, audio_signal_length, targets, target_lens, *_ = batch
            # LEAN: audio_signal stays in host memory; process_signal hands each sub-batch to the featurizer
            audio_signal_length = audio_signal_length.to(self.device)
            targets = targets.to(self.device)
            preds = self.forward(
                audio_signal=audio_signal,
                audio_signal_length=audio_signal_length,
            )
            self._get_aux_test_batch_evaluations(batch_idx, preds, targets, target_lens)
            preds = preds.detach().to('cpu')
            if preds.shape[0] == 1:  # batch size = 1
                self.preds_total_list.append(preds)
            else:
                self.preds_total_list.extend(torch.split(preds, [1] * preds.shape[0]))

    logging.info(f"Batch F1Acc. MEAN: {torch.mean(torch.tensor(self.batch_f1_accs_list))}")
    logging.info(f"Batch Precision MEAN: {torch.mean(torch.tensor(self.batch_precision_list))}")
    logging.info(f"Batch Recall MEAN: {torch.mean(torch.tensor(self.batch_recall_list))}")
    logging.info(f"Batch ATS F1Acc. MEAN: {torch.mean(torch.tensor(self.batch_f1_accs_ats_list))}")


def install():
    """Class-level patches for an end-to-end run of the official script (the featurizer instance is switched on first use)."""
    SortformerEncLabelModel.test_batch = lean_test_batch
    SortformerEncLabelModel.process_signal = lean_process_signal
    SortformerEncLabelModel.oom_safe_feature_extraction = lean_oom_safe_feature_extraction
    SPY['installed'] = True


def report():
    out = dict(SPY)
    out['peak_allocated_gib'] = _peak_gib()
    out['peak_reserved_gib'] = round(torch.cuda.max_memory_reserved() / 2**30, 3) if torch.cuda.is_initialized() else None
    out['patched_code_ran'] = bool(SPY['featurizer_forward_lean'] > 0 and SPY['lean_stft'] == SPY['featurizer_forward_lean']
                                  and SPY['lean_power_sum'] == SPY['featurizer_forward_lean'])
    return out


@atexit.register
def _write_spy():
    # v3: only a process that ran a patched function writes the record. Child interpreters that inherit PYTHONPATH (e.g. the
    # torch._inductor compile workers) import this hook too and would otherwise overwrite it with zero counters at their exit.
    path = os.environ.get('NEMOTRON_LEAN_SPY')
    if path and (SPY['test_batch'] or SPY['process_signal'] or SPY['featurizer_forward_lean']):
        with open(path, 'w') as stream:
            json.dump(report(), stream, indent=1)


if os.environ.get('NEMOTRON_LEAN') == '1':
    install()
