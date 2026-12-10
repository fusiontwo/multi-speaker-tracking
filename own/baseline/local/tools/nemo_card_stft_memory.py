"""Nemotron: how much memory the card's command needs for one batched torch.stft, per channel (CPU only).

    .artifacts/env/nemotron-official-cu13/bin/python -I tools/nemo_card_stft_memory.py

1. Memory model, measured. The featurizer's torch.stft call (n_fft 512, hop 160, window 400, center, constant padding) runs on a
   CPU batch, and the rise of the process's peak resident memory is compared with the tensor sizes. ATen holds the padded
   input, the windowed frames (frames x 512 float32) and the complex output (frames x 257 complex64) at the same time.
2. Per channel, the card's sub-batches. The scored run's manifest is presorted by duration, longest first (presort_manifest
   defaults to True), split into batches of the command's batch_size and cut at the card's max_batch_dur (36000 s) by the
   official loop. This gives the largest sub-batch, and the memory its STFT alone needs under the measured model.
Writes evidence/inputs/nemotron-card-stft-memory.json.
"""
import json
from pathlib import Path
import resource

import torch

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
torch.set_num_threads(4)
n, length = 4, 25_000_000
x = torch.randn(n, length)
window = torch.hann_window(400, periodic=False)
before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
y = torch.stft(x, n_fft=512, hop_length=160, win_length=400, center=True, window=window, return_complex=True, pad_mode='constant')
rise = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 - before
frames = y.shape[-1]
parts = dict(padded_input=n * (length + 512) * 4, windowed_frames=n * frames * 512 * 4, complex_output=y.numel() * y.element_size())
model = dict(input_bytes=x.numel() * 4, peak_rise_bytes=rise, held_at_once_bytes=sum(parts.values()), parts=parts,
             factor_of_input=sum(parts.values()) / (x.numel() * 4), measured_factor=rise / (x.numel() * 4))


def partition(lengths, limit, sample_rate=16000):
    if not (limit > 0 and limit < len(lengths) * max(lengths) / sample_rate):
        return [[0, len(lengths)]]
    out, start = [], 0
    while start < len(lengths):
        end, local = start + 1, lengths[start]
        while end < len(lengths):
            candidate = max(local, lengths[end])
            if (end - start + 1) * candidate / sample_rate > limit:
                break
            local, end = candidate, end + 1
        out.append([start, end])
        start = end
    return out


channels = {}
for channel in ('sdm', 'ihm', 'ali-far', 'ali-near', 'nsf-sc'):
    folder = root/'outputs'/f'nemo-official-cu13-{channel}-30.4'
    command = json.loads((folder/'command.json').read_bytes())
    batch = int(next(a.split('=', 1)[1] for a in command[2:] if a.startswith('batch_size=')))
    lengths = sorted((round(json.loads(line)['duration'] * 16000) for line in (folder/'audio.jsonl').read_text().splitlines()), reverse=True)
    largest = 0
    batches = []
    for i in range(0, len(lengths), batch):
        group = lengths[i:i + batch]
        cut = partition(group, 36000.0)
        batches.append(dict(recordings=len(group), longest_s=round(max(group) / 16000, 1), card_sub_batches=cut))
        for s, e in cut:
            largest = max(largest, (e - s) * max(group[s:e]) * 4)
    channels[channel] = dict(recordings=len(lengths), batch_size=batch, batches=batches, largest_sub_batch_input_gib=largest / 2**30,
                             stft_needs_gib=largest * model['factor_of_input'] / 2**30)
gpu_total_gib = 15.44  # torch.cuda.get_device_properties(0).total_memory of this RTX 5080, from the OOM messages
result = dict(memory_model=model, channels=channels, gpu_total_gib=gpu_total_gib,
              conclusion={c: ('fits' if v['stft_needs_gib'] < gpu_total_gib - 1 else 'exceeds the GPU') for c, v in channels.items()},
              note='The STFT alone; the official code also keeps the whole padded batch and the preemphasized copy on the GPU.')
(base/'evidence/inputs/nemotron-card-stft-memory.json').write_text(json.dumps(result, indent=1)+'\n')
print('measured rise %.2f GiB for %.2f GiB input (model %.2f x)' % (rise / 2**30, x.numel() * 4 / 2**30, model['factor_of_input']))
for c, v in channels.items():
    print(c, 'largest card sub-batch %.2f GiB -> STFT %.1f GiB' % (v['largest_sub_batch_input_gib'], v['stft_needs_gib']), result['conclusion'][c])
