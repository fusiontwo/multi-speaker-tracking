"""Exact decomposition of the card command's GPU memory peak (max_batch_dur 36000), from stored records only (CPU, read-only).

Code path (NeMo 9b3fd80, unchanged): e2e_diarize_speech.py -> SortformerEncLabelModel.test_batch (sortformer_diar_models.py:2041-
2048: audio, lengths AND targets moved to the GPU) -> forward -> process_signal (:882: split only if max_batch_dur < B*T/sr) ->
oom_safe_feature_extraction (:787-853: fixed duration budget, no OOM handling) -> AudioToMelSpectrogramPreprocessor.forward
(audio_preprocessing.py:92, fp32) -> FilterbankFeatures.forward (features.py:630-715):
  pre-emphasis: timemask [b, T] bool (held to the end of forward), cat -> x [b, T] fp32, masked_fill -> x [b, T] fp32
  torch.stft (features.py:452-464, center=True, pad_mode constant): torch/functional.py pads -> [b, T+512] fp32, then ATen
  stft materialises the windowed frames [b, F, 512] fp32 (as_strided(...).mul(window)) and _fft_r2c returns [b, F, 257] complex64.
  At the end of _fft_r2c all of: resident + timemask + x + padded + frames + complex output are alive -> the peak.
  Then view_as_real -> pow(2) [b,257,F,2] fp32 while the complex output is alive (second, lower peak), sum, sqrt, mel matmul, log.
Resident during the feature stage: bf16 weights (99,263,843 parameters from model_weights.ckpt), the whole padded audio batch
[B, T] fp32, and (official test_batch only) the 10-ms targets [B, T/160+1, max speakers in batch] fp32.
Checks: the hook of tools/nemo_full_batch_features.py (no targets on the GPU) measured allocated_peak 21.444 GiB (AMI) /
21.061 GiB (AliMeeting Far) with the counting allocator; the OOM record of the literal card command (cu13, 2026-11-28 16:42 and
16:50) says "Tried to allocate 6.80 GiB ... 7.88 GiB is allocated by PyTorch ... 231.41 MiB reserved but unallocated ...
this process has 8.40 GiB memory in use" with the exception raised inside _VF.stft (log lines 209-231).
Usage: python3 -I memory_decomposition.py OUT.json
"""
import json
import sys
from pathlib import Path

BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')
GiB = 2 ** 30
PARAMS = 99_263_843          # counted on CPU from Nemotron-3-Diarization.nemo/model_weights.ckpt (363 bf16 tensors)
N_FFT, HOP, SR, CARD = 512, 160, 16000, 36000.0


def partition(lengths, limit):
    """oom_safe_feature_extraction's loop (sortformer_diar_models.py:814-836)."""
    out, start = [], 0
    while start < len(lengths):
        end, local = start + 1, lengths[start]
        while end < len(lengths):
            cand = max(local, lengths[end])
            if (end - start + 1) * cand / SR > limit:
                break
            local, end = cand, end + 1
        out.append((start, end, local))
        start = end
    return out


def frames(t):
    return 1 + (t + 2 * (N_FFT // 2) - N_FFT) // HOP


def decompose(record, max_spk):
    batch = record['default']['result']['batches'][0]
    lengths = batch['sample_lengths']
    B, T = len(lengths), batch['padded_samples']
    resident = dict(weights_bf16=PARAMS * 2, audio_batch_fp32=B * T * 4, lengths=B * 8)
    targets = B * (T // HOP + 1) * max_spk * 4
    subs = []
    for s, e, local in partition(lengths, CARD):
        b, F = e - s, frames(local)
        t = dict(timemask_bool=b * local, preemph_x_fp32=b * local * 4, center_padded_fp32=b * (local + N_FFT) * 4,
                 windowed_frames_fp32=b * F * N_FFT * 4, complex_out_c64=b * F * (N_FFT // 2 + 1) * 8)
        second = dict(timemask_bool=t['timemask_bool'], complex_out_c64=t['complex_out_c64'],
                      pow_fp32=b * F * (N_FFT // 2 + 1) * 2 * 4)
        subs.append(dict(rows=[s, e], local_samples=local, stft_frames=F, transient_at_stft=t,
                         transient_at_stft_gib=round(sum(t.values()) / GiB, 4),
                         transient_at_magnitude_gib=round(sum(second.values()) / GiB, 4)))
    head = max(subs, key=lambda x: x['transient_at_stft_gib'])
    res = sum(resident.values())
    full_feature_buffer = B * 128 * (-(-(frames(T)) // 16) * 16) * 2  # bf16, pad_to 16; allocated after the first sub-batch
    out = dict(B=B, T=T, longest_s=round(T / SR, 2), card_sub_batches=[x['rows'] for x in subs], sub_batches=subs,
               resident_bytes=resident, resident_gib=round(res / GiB, 4), targets_10ms_fp32_gib=round(targets / GiB, 4),
               full_feature_buffer_bf16_gib=round(full_feature_buffer / GiB, 4),
               predicted_hook_peak_gib=round((res + sum(head['transient_at_stft'].values())) / GiB, 4),
               predicted_official_peak_gib=round((res + targets + sum(head['transient_at_stft'].values())) / GiB, 4),
               predicted_official_allocated_at_window_alloc_gib=round(
                   (res + targets + sum(v for k, v in head['transient_at_stft'].items()
                                        if k in ('timemask_bool', 'preemph_x_fp32', 'center_padded_fp32'))) / GiB, 4),
               windowed_frames_request_gib=round(head['transient_at_stft']['windowed_frames_fp32'] / GiB, 4))
    return out


def main():
    ev = BASE / 'evidence/inputs'
    report = {}
    for ch, max_spk in (('sdm', 4), ('ali-far', 4)):
        rec = json.loads((ev / f'nemotron-full-batch-features-nemo-official-cu13-{ch}-30.4-cu12.json').read_text())
        d = decompose(rec, max_spk)
        card_mem = rec['managed']['result']['batches'][0]['card']['memory']
        ours_mem = rec['default']['result']['batches'][0]['ours']['memory']
        d['measured_hook_card_allocated_peak_gib'] = card_mem['allocated_peak_gib']
        d['measured_hook_3000_allocated_peak_gib_default_allocator'] = ours_mem['allocated_peak_gib']
        d['hook_residual_gib'] = round(card_mem['allocated_peak_gib'] - d['predicted_hook_peak_gib'], 4)
        report[ch] = d
        print(ch, 'resident', d['resident_gib'], 'targets', d['targets_10ms_fp32_gib'], 'head STFT transient',
              max(x['transient_at_stft_gib'] for x in d['sub_batches']), 'pred hook', d['predicted_hook_peak_gib'], 'measured',
              d['measured_hook_card_allocated_peak_gib'], 'pred official', d['predicted_official_peak_gib'],
              'at window alloc', d['predicted_official_allocated_at_window_alloc_gib'], 'request', d['windowed_frames_request_gib'])
    oom = dict(source='.artifacts/logs/nemo-official-cu13-sdm-30.4-literal.log:231 and :384 (cu13, 2026-11-28 16:42 / 16:52)',
               requested_gib=6.80, allocated_by_pytorch_gib=7.88, reserved_unallocated_gib=round(231.41 / 1024, 4),
               process_in_use_gib=8.40, total_capacity_gib=15.44)
    oom['non_pytorch_context_gib'] = round(oom['process_in_use_gib'] - oom['allocated_by_pytorch_gib'] - oom['reserved_unallocated_gib'], 3)
    report['oom_record_check'] = dict(**oom, predicted_allocated_at_request_gib=report['sdm']['predicted_official_allocated_at_window_alloc_gib'],
                                      predicted_request_gib=report['sdm']['windowed_frames_request_gib'])
    # control-default runs (stored 3000 command, default allocator): whole-run peaks, and device-wide used (incl. desktop)
    ctl = {}
    for st in ('cu13', 'cu12'):
        m = json.loads((BASE / f'.artifacts/outputs/nemo-card-control-default-{st}-sdm-30.4/memory.json').read_text())
        mon = json.loads((ev / f'nemotron-card-control-default-{st}-sdm-30.4.json').read_text())['monitor']
        ctl[st] = dict(allocated_peak_gib=round(m['allocated_peak'], 3), reserved_peak_gib=round(m['reserved_peak'], 3),
                       device_used_max_gib=round(mon['gpu_used_max_mib'] / 1024, 3),
                       device_used_minus_reserved_gib=round(mon['gpu_used_max_mib'] / 1024 - m['reserved_peak'], 3))
    report['control_default_3000_runs'] = ctl
    need = {}
    for ch in ('sdm', 'ali-far'):
        a = report[ch]['predicted_official_peak_gib']
        need[ch] = dict(allocated_peak_gib=a, context_gib=oom['non_pytorch_context_gib'],
                        device_need_expandable_segments_gib=round(a + oom['non_pytorch_context_gib'] + 0.05, 2),
                        device_need_default_allocator_gib=[round(a + oom['non_pytorch_context_gib'] + 0.23, 2),
                                                           round(a + oom['non_pytorch_context_gib'] + 0.70, 2)])
    report['device_need'] = dict(per_condition=need, note='headless; add the memory of any other process on the GPU (desktop here '
                                 '~0.75 GiB). 0.23 GiB = reserved-unallocated in the OOM record; 0.70 GiB = reserved-allocated on '
                                 'the NOTSOFAR-1 card runs (9.756-9.068); expandable_segments margin 0.05 GiB is an assumption.')
    Path(sys.argv[1]).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report['oom_record_check']), json.dumps(report['device_need']['per_condition']), json.dumps(ctl), sep='\n')


if __name__ == '__main__':
    main()
