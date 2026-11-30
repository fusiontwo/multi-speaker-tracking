"""PROPOSED experiment E1 (NOT RUN; GPU; must be registered in PROTOCOL.md first). Diagnostic only: it cannot make a Strict PASS.

Question: does stack A (env/nemotron-official-cu13) give, for the card's max_batch_dur=36000 feature sub-batch SHAPES that fit a
16 GB GPU, the same bf16 features as the stored max_batch_dur=3000 path? Two parts, both with the unchanged official featurizer
(SortformerEncLabelModel.preprocessor of NeMo 9b3fd80, model restored and cast to bf16 exactly as e2e_diarize_speech.py:326-357
does, under its torch.inference_mode() + bf16 autocast, with its own presorted test dataloader, batch_size=32):
  tail   the card's non-head sub-batches exactly as oom_safe_feature_extraction forms them: AMI SDM rows [12,16) cropped to their
         own longest row, AliMeeting Far rows [17,20) likewise (4/16 and 3/20 recordings at the card's exact sub-batch shape);
  sweep  rows [0,k) cropped to the batch's longest row L0 (the head sub-batch's width), k = 1, 2, 3, 4, 6, 8, each only if
         torch.cuda.mem_get_info() shows room for it plus 0.3 GiB. The card's head plan is k = 12 (AMI) / 17 (AliMeeting); it
         does not fit (21.4 GiB), so this only shows whether the batch count changes cu13's FFT/mel-GEMM results at width L0.
Each row's valid frames (bf16, [128, length]) are hashed exactly as tools/nemo_full_batch_features.py hashes them and compared
with the stored cu13 3000 hashes (evidence/inputs/nemotron-full-batch-features-nemo-official-cu13-<ch>-30.4-cu13.json,
default.result.batches[0].ours.recordings[uid].valid_sha256). Default PyTorch allocator only (no unified memory), both GPU
leases, the unchanged resource guards of tools/nemo_managed.run_monitored. Per cuFFT docs section 2.13, results are bitwise
reproducible only for identical plan parameters, cuFFT version and GPU model, and batched plans may combine signals across
batches: a pass at k <= 8 does NOT prove k = 12 / 17.
Command (after registration):
    python3 audit/nemotron-strict-analysis-20261201/scripts/proposed_e1_cu13_card_shape_features.py \
        --registered "<exact PROTOCOL.md heading of the registration>" sdm ali-far
Writes audit/nemotron-strict-analysis-20261201/out/e1-<ch>-cu13.json.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

BASE = Path('/home/yereum/proj/multi-speaker/own/baseline')
sys.path.insert(0, str(BASE / 'tools'))
import nemo_managed  # noqa: E402

ROOT = (BASE / '.artifacts').resolve()
HOOK = r'''
import hashlib, json, os
import torch
from nemo.collections.asr.models import SortformerEncLabelModel

OUT, STORED = os.environ['E1_OUT'], json.loads(open(os.environ['E1_STORED']).read())
GiB = 2 ** 30


def digest(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def feats(self, audio_rows, lengths):
    torch.cuda.reset_peak_memory_stats()
    x, n = self.preprocessor(input_signal=audio_rows, length=lengths)
    x, n = x.cpu(), n.cpu()
    return [(x[i, :, : int(n[i])], int(n[i])) for i in range(x.shape[0])], round(torch.cuda.max_memory_allocated() / GiB, 3)


def run(self):
    with open(str(self._cfg.test_ds.manifest_filepath)) as s:
        names = [os.path.splitext(os.path.basename(json.loads(l)['audio_filepath']))[0] for l in s if l.strip()]
    stored = STORED['default']['result']['batches'][0]['ours']['recordings']
    audio, lengths, *_ = next(iter(self._test_dl))
    assert audio.shape[0] == len(names), 'one test batch expected'
    L = lengths.tolist()
    sr = self.preprocessor._cfg.sample_rate
    parts, start = [], 0                       # oom_safe_feature_extraction's loop at the card's 36000
    while start < len(L):
        end, local = start + 1, L[start]
        while end < len(L) and (end - start + 1) * max(local, L[end]) / sr <= 36000.0:
            local, end = max(local, L[end]), end + 1
        parts.append((start, end, local))
        start = end
    out = dict(card_sub_batches=[[s, e] for s, e, _ in parts], tail=[], sweep=[])
    with torch.no_grad():
        for s, e, local in parts[1:]:
            rows, peak = feats(self, audio[s:e, :local].to(self.device), lengths[s:e].to(self.device))
            out['tail'].append(dict(rows=[s, e], width=local, peak_gib=peak, recordings={
                names[s + i]: dict(length=n, equal_to_3000=digest(r) == stored[names[s + i]]['valid_sha256']) for i, (r, n) in enumerate(rows)}))
        L0 = L[0]
        for k in (1, 2, 3, 4, 6, 8):
            need = k * L0 * 4 + 18.42 * GiB * k / 12 * (L0 / 47556096)
            free = torch.cuda.mem_get_info()[0]
            if free < need + 0.3 * GiB:
                out['sweep'].append(dict(k=k, skipped=f'needs {need / GiB:.2f} GiB + 0.3, free {free / GiB:.2f} GiB'))
                continue
            rows, peak = feats(self, audio[0:k, :L0].to(self.device), lengths[0:k].to(self.device))
            out['sweep'].append(dict(k=k, width=L0, peak_gib=peak, recordings={
                names[i]: dict(length=n, equal_to_3000=digest(r) == stored[names[i]]['valid_sha256']) for i, (r, n) in enumerate(rows)}))
            torch.cuda.empty_cache()
    out['all_equal'] = all(v['equal_to_3000'] for part in out['tail'] + out['sweep'] for v in part.get('recordings', {}).values())
    open(OUT, 'w').write(json.dumps(out, indent=1))
    os._exit(0)


SortformerEncLabelModel.test_batch = run
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--registered', required=True, help='exact PROTOCOL.md heading registering E1 before it runs')
    ap.add_argument('channels', nargs='+', choices=('sdm', 'ali-far'))
    args = ap.parse_args()
    if args.registered not in (BASE / 'PROTOCOL.md').read_text():
        raise SystemExit('E1 is not registered in PROTOCOL.md: refusing to run')
    for ch in args.channels:
        run = f'nemo-official-cu13-{ch}-30.4'
        command = json.loads((ROOT / 'outputs' / run / 'command.json').read_bytes())
        stored = BASE / 'evidence/inputs' / f'nemotron-full-batch-features-{run}-cu13.json'
        work = ROOT / 'outputs' / f'nemo-e1-card-shape-features-{ch}-cu13'
        if work.exists():
            shutil.rmtree(work)
        hook = nemo_managed.install(work / 'hook')
        (hook / 'nemo_hook_main.py').write_text(HOOK)
        argv = [str(ROOT / 'env/nemotron-official-cu13/bin/python'), command[1]]
        for arg in command[2:]:
            key = arg.split('=', 1)[0]
            if key in ('out_rttm_dir', 'out_preds_tensors'):
                arg = f"{key}={work / ('rttm' if key == 'out_rttm_dir' else 'predictions.pt')}"
            argv.append(arg)
        result = BASE / 'audit/nemotron-strict-analysis-20261201/out' / f'e1-{ch}-cu13.json'
        env = dict(os.environ, PYTHONPATH=str(hook), NEMO_HOOK_MAIN='nemo_hook_main', E1_OUT=str(result), E1_STORED=str(stored),
                   HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        env.pop('NEMO_MANAGED_ALLOC', None)
        measured = nemo_managed.run_monitored(['flock', str(ROOT / 'large-gpu.lock'), 'flock', str(ROOT / 'dicow-second-gpu.lock'), *argv],
                                              work, env, work / 'log.txt', time_limit_s=1800)
        print(ch, json.dumps(measured), result.read_text()[:2000] if result.is_file() else 'no result', flush=True)


if __name__ == '__main__':
    main()
