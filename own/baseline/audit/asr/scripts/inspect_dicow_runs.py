#!/usr/bin/env python3
"""Read-only inspection of DiCoW A/B run folders: sources, environments, reuse, inodes, timestamps."""
import json, os, sys, gzip, hashlib, collections, glob
from pathlib import Path
root = Path('/home/yereum/speech-official-XyMSS1')
out = root/'outputs'
splits = sys.argv[1:] or ['ami-sdm', 'ami-ihm', 'lsmix-1', 'lsmix-2']

def runs(s):
    return {('oracle', 'A'): out/f'dicow-{s}-oracle-ctc-native', ('oracle', 'B'): out/f'dicow-independent-{s}-oracle-native',
            ('diar', 'A'): out/f'dicow-{s}-diar-direct-ctc-native', ('diar', 'B'): out/f'dicow-independent-{s}-diar-direct-native'}

report = {}
for s in splits:
    for (kind, inst), folder in runs(s).items():
        info = dict(folder=str(folder), groups=0, sources=collections.Counter(), pythons=collections.Counter(),
                    reused=[], batch_modes=collections.Counter(), batch_sources=collections.Counter(), torch=collections.Counter(),
                    feature_cache=collections.Counter(), cuda_recurrence=collections.Counter(), ctc_trace_checks=collections.Counter(),
                    failed_attempts=0, first_mtime=None, last_mtime=None, n_hyp=0)
        if not folder.is_dir():
            report[f'{s}:{kind}:{inst}'] = 'MISSING'; continue
        for g in sorted(folder.glob('group-*')):
            info['groups'] += 1
            for a in sorted(g.glob('attempt-*')):
                if (a/'failed.json').exists():
                    info['failed_attempts'] += 1
                if not (a/'completed.json').exists():
                    continue
                rt = a/'decode/runtime.json'
                r = json.loads(rt.read_bytes()) if rt.exists() else {}
                info['sources'][r.get('source', 'NONE')] += 1
                info['pythons'][r.get('python', 'NONE')] += 1
                info['torch'][str(r.get('runtime_packages', {}).get('torch'))] += 1
                info['feature_cache'][('feature_cache_sha256' in r)] += 1
                info['cuda_recurrence'][('cuda_recurrence_sha256' in r)] += 1
                if (a/'reused-group.json').exists():
                    info['reused'].append(json.loads((a/'reused-group.json').read_bytes())['original'])
                bo = a/'decode/batch-origins.jsonl'
                if bo.exists():
                    for line in bo.read_text().splitlines():
                        d = json.loads(line)
                        info['batch_modes'][d['mode']] += 1
                        src = d['source']
                        info['batch_sources'][('self' if Path(src).resolve() == (a/'decode').resolve() else 'other:' + str(Path(src).relative_to(out)) if src.startswith(str(out)) else src)] += 1
                tr = a/'decode/ctc-recurrence.json'
                if tr.exists():
                    t = json.loads(tr.read_bytes())
                    info['ctc_trace_checks'][len(t.get('checks', []))] += 1
                for p in (a/'decode').rglob('tcp_wer_hyp.json'):
                    info['n_hyp'] += 1
                    m = p.stat().st_mtime
                    info['first_mtime'] = m if info['first_mtime'] is None else min(m, info['first_mtime'])
                    info['last_mtime'] = m if info['last_mtime'] is None else max(m, info['last_mtime'])
        import time
        for k in ('first_mtime', 'last_mtime'):
            if info[k]:
                info[k] = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(info[k]))
        for k in list(info):
            if isinstance(info[k], collections.Counter):
                info[k] = dict(info[k])
        report[f'{s}:{kind}:{inst}'] = info
print(json.dumps(report, indent=1, default=str))
