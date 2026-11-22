"""Paper 4 s / 2 s overlap inference with estimate-only stream association.

The paper does not specify a similarity formula or seam rule. Waveform squared
error plus midpoint cuts are explicit choices, never claimed as author code.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.optimize import linear_sum_assignment
import soundfile as sf
import torch

from evaluation.io import digest
from .system import load_trained


def stitch(audio, infer, sample_rate=16000, chunk_seconds=4., hop_seconds=2.):
    if audio.ndim != 2 or audio.shape[-1] == 0 or not torch.isfinite(audio).all():
        raise ValueError('Finite synchronized [channel,sample] input required')
    n = audio.shape[-1]
    chunk, hop = round(chunk_seconds*sample_rate), round(hop_seconds*sample_rate)
    if not 0 < hop < chunk:
        raise ValueError('Positive overlapping chunk/hop required')
    starts = list(range(0, max(n-chunk, 0)+hop, hop))
    output, previous, rows = None, None, []
    write_start = 0
    for start in starts:
        valid = min(chunk, n-start)
        x = torch.nn.functional.pad(audio[:, start:start+valid], (0, chunk-valid))
        current = infer(x[None])[0].detach().cpu()
        if current.ndim != 2 or current.shape[-1] != chunk or not torch.isfinite(current).all():
            raise ValueError('Invalid chunk output; no silent repair')
        if output is None:
            output = current.new_empty((len(current), n))
        permutation = np.arange(len(current))
        boundary = None
        if previous is not None:
            previous_start = rows[-1]['start_sample']
            overlap = min(previous_start+chunk, n)-start
            left = previous[:, start-previous_start:start-previous_start+overlap]
            right = current[:, :overlap]
            cost = ((left[:, None].double()-right[None].double())**2).mean(-1).numpy()
            indices, permutation = linear_sum_assignment(cost)
            assert np.array_equal(indices, np.arange(len(current)))
            current = current[permutation]
            boundary = start + overlap//2
            output[:, write_start:boundary] = previous[:, write_start-previous_start:boundary-previous_start]
            write_start = boundary
        rows.append(dict(start_sample=start, valid_samples=valid,
            right_padding_samples=chunk-valid, permutation=permutation.tolist(), seam_sample=boundary))
        previous = current
    output[:, write_start:] = previous[:, write_start-starts[-1]:n-starts[-1]]
    return output, rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True);p.add_argument('--input', required=True)
    p.add_argument('--output', required=True);p.add_argument('--device', default='cuda')
    a = p.parse_args();out = Path(a.output);out.mkdir(parents=True, exist_ok=False)
    model, saved = load_trained(a.checkpoint, a.device);model.eval()
    audio, rate = sf.read(a.input, dtype='float32', always_2d=True)
    if rate != saved['config']['sample_rate']:
        raise ValueError('Explicit shared-channel resampling required')
    if a.device.startswith('cuda'):
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    with torch.inference_mode():
        y, chunks = stitch(torch.from_numpy(audio.T).to(a.device), model, sample_rate=rate)
    if a.device.startswith('cuda'):torch.cuda.synchronize()
    seconds = time.perf_counter()-begin
    paths=[]
    for i, stream in enumerate(y):
        path=out/f'stream_{i}.wav';sf.write(path, stream.numpy(), rate, subtype='FLOAT');paths.append(path)
    result=dict(status='completed_trained_waveform_inference', input_sha256=digest(a.input),
        checkpoint_sha256=digest(a.checkpoint), output_hashes={str(p):digest(p) for p in paths},
        sample_rate=rate, input_samples=len(audio), runtime_seconds=seconds,
        processing_RTF=seconds/(len(audio)/rate), chunks=chunks,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated() if a.device.startswith('cuda') else None,
        cost_scope='chunk construction, transfer, inference, matching and stitching; excludes initial file/model load and output serialization',
        association='Hungarian minimum overlap waveform squared error; estimated outputs only',
        seam='midpoint cut; right-zero-padded tail; explicit unpublished choices',
        original_paper_reproduction=False)
    (out/'summary.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':main()
