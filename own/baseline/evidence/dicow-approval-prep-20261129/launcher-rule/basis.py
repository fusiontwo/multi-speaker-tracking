"""Basis of the DiCoW launcher-equivalence rule (user directive 2026-11-30 §2.5: not the item parity alone, the release's actual
batch-splitting rule). Read-only; writes evidence/inputs/dicow-launcher-rule-basis-20261130.json.

1. The batch split under `torchrun --nproc-per-node=8` is done by accelerate's BatchSamplerShard and the HF Trainer's eval loop.
   It was measured with a real 8-process run for Dixtral (evidence/inputs/dixtral-torchrun-datapath-*.json, which hash the library
   files). Here every one of those files is hashed in both DiCoW official installations: equal bytes = the same rule.
2. DiCoW's own code decides only the item order and the aggregation: a map-style dataset, one item per (cut, sorted speaker), no
   sampler or eval-dataloader override, the HF evaluation loop, and the first occurrence of an item kept. Each fact is checked
   against the untouched tree's text at the cited lines.
3. Per approved condition: item count and parity (from each installation's own launcher record, i.e. its own cut set), and what the
   rule implies.

    python3 evidence/dicow-approval-prep-20261129/launcher-rule/basis.py

Revised 2026-11-30 (independent re-audit DC-m7): the code facts are checked in both official trees (a and b), the decode
configuration too; superseded launcher records are skipped; the rule text is corrected (with an odd count the filler batches
are shifted pairs), and the re-audit's real 8-process CPU runs of the DiCoW data path in both environments are cited
(audit/reaudit-dicow/out/launcher/summary.json). The first version is kept as basis.py.20261130-0047.
"""
import glob, hashlib, json, re, time
from pathlib import Path

base = Path(__file__).resolve().parents[3]
root = (base/'.artifacts').resolve()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
measured = {}
for f in sorted(glob.glob(str(base/'evidence/inputs/dixtral-torchrun-datapath-lsmix-[123].json'))):
    d = json.loads(Path(f).read_bytes())
    measured[str(Path(f).relative_to(base))] = dict(passed=d['passed'], world_size=d['world_size'], per_device_eval_batch_size=d['per_device_eval_batch_size'],
                                                    packages={k: v['sha256'] for k, v in d['runtime']['packages'].items()}, evidence_sha256=sha(f))
ref = next(iter(measured.values()))['packages']
assert all(m['packages'] == ref and m['passed'] for m in measured.values())
libraries = {}
for env in ('dicow-official-torch270', 'dicow-official-torch270-b'):
    site = next((root/'env'/env/'lib').glob('python*/site-packages'))
    libraries[env] = {k: (site/k).is_file() and sha(site/k) == h for k, h in ref.items()}
trees = [root/'src/ts-asr-pristine-4f100c039dd1', root/'src/ts-asr-pristine-4f100c039dd1-b']
line = lambda tree, f, n: (tree/f).read_text().splitlines()[n-1]
facts = [  # (file, line, required text, meaning)
    ('src/data/local_datasets.py', 118, 'return sorted(spks)', 'speakers of a cut in sorted order'),
    ('src/data/local_datasets.py', 160, 'self.to_index_mapping = np.cumsum(', 'item index = cumulative speaker count over the cuts, in cut-list order'),
    ('src/data/local_datasets.py', 482, 'class TS_ASR_Dataset(TS_ASR_DatasetSuperclass, Dataset):', 'map-style dataset (not iterable): sharded by the batch sampler'),
    ('src/data/local_datasets.py', 487, 'return self.to_index_mapping[-1]', 'len = number of (cut, speaker) items'),
    ('src/data/local_datasets.py', 496, "cut_index = np.searchsorted(self.to_index_mapping, idx, side='right')", 'item idx -> its cut'),
    ('src/data/local_datasets.py', 499, 'local_sid = (idx - self.to_index_mapping[cut_index]) % len(spks)', 'item idx -> its speaker within the cut'),
    ('src/utils/trainers.py', 179, 'output = super().evaluation_loop(dataloader, description, prediction_loss_only, ignore_keys, metric_key_prefix)', 'the HF evaluation loop itself'),
    ('src/utils/evaluation.py', 262, 'if (cut_id, spk_id) in processed_sessions_ids:', 'an item seen before is dropped: the first occurrence is kept'),
    ('src/utils/evaluation.py', 276, 'processed_sessions_ids.add((cut_id, spk_id))', 'an item is marked seen when first processed'),
    ('configs/decode/dicow_v3_beam_joint.yaml', 9, 'per_device_eval_batch_size: 2', 'two items per device batch'),
]
checked = [dict(tree=str(tree.relative_to(root)), file=f, line=n, text=t, meaning=m, present=t in line(tree, f, n)) for tree in trees for f, n, t, m in facts]
diar_profile = [(tree/'configs/decode/dicow_v3_beam_joint_diar.yaml').read_text() for tree in trees]
checked.append(dict(file='configs/decode/dicow_v3_beam_joint_diar.yaml', meaning='inherits dicow_v3_beam_joint and sets no batch size of its own',
                    present=all('dicow_v3_beam_joint' in c and 'batch_size' not in c for c in diar_profile)))
overrides = sorted({str(p.relative_to(root)) for tree in trees for p in (tree/'src').rglob('*.py')
                    if re.search(r'get_eval_dataloader|_get_eval_sampler|BatchSampler|DistributedSampler|even_batches|split_batches', p.read_text(errors='replace'))})
conditions = {}
for f in sorted(glob.glob(str(base/'evidence/inputs/dicow-launcher-batch*.json'))):
    if '-superseded-' in f:
        continue
    d = json.loads(Path(f).read_bytes())
    conditions.setdefault(d['run'], {})[d['installation']] = dict(items=d['items'], odd=d['odd'], passed=d.get('passed'),
                                                                    identical=d.get('identical_to_single_process'), record=str(Path(f).relative_to(base)))
rule = ('accelerate 1.8.1 BatchSamplerShard (measured for Dixtral; re-derived and run for DiCoW by the independent re-audit, '
        'audit/reaudit-dicow/out/launcher/summary.json): consecutive pairs of items, batch j to rank j mod 8; the items continue '
        'cyclically from item 0 until the last step is full; the gather is accelerator.gather (no truncation). Even item count: every '
        'natural batch is the same pair as in one process (same partner, so the same padding); the filler batches [0,1], [2,3], ... '
        'are gathered after every natural batch and dropped by the first-occurrence rule; hence the same hypotheses and the same '
        'score. Odd: the last natural batch is [last item, item 0]; the filler batches after it are shifted pairs [1,2], [3,4], ... '
        'and are dropped the same way; so only the last item can differ, and the launcher check decodes exactly that batch with the '
        'official process.')
out = dict(created=time.strftime('%F %T'), measured_runs=measured, library_files_equal_to_measured_runtime=libraries,
           dicow_code_facts=checked, sampler_or_dataloader_overrides_in_src=overrides, rule=rule, conditions=conditions,
           real_8_process_runs='audit/reaudit-dicow/out/launcher/summary.json (independent re-audit, CPU, gloo, both environments)',
           holds=all(all(v.values()) for v in libraries.values()) and all(c['present'] for c in checked) and not overrides)
target = base/'evidence/inputs/dicow-launcher-rule-basis-20261130.json'
target.write_text(json.dumps(out, indent=1) + '\n')
print('holds', out['holds'], '| libraries', {e: sum(v.values()) for e, v in libraries.items()}, 'of', len(ref), '| facts', sum(c['present'] for c in checked), 'of', len(checked), '| overrides', overrides)
for run, v in sorted(conditions.items()):
    print(run, {i: (x['items'], 'odd' if x['odd'] else 'even', x['identical']) for i, x in sorted(v.items())})
