"""Dixtral: controlled experiment for the launcher deviation (independent audit remediation, audit/asr/FINDINGS.md M6).

    python3 tools/dixtral_launcher_control.py lsmix-1 [lsmix-2 lsmix-3]

The release decodes with `torchrun --nproc-per-node=8` (scripts/submit_slurm.sh) at per_device_eval_batch_size 2; here one process
decodes, because there is one GPU. The pinned transformers 4.55 Trainer returns no eval sampler when world_size > 1
(trainer.py, _get_eval_sampler), so the DataLoader keeps its sequential order. Accelerate's prepare() then deals the consecutive
2-recording batches round-robin to the 8 ranks (BatchSamplerShard, even_batches): rank p decodes batches p, p+8, p+16, ... in
order. This experiment decodes each rank's shard as its own official decode (recipes/dixtral_asr.sh, unchanged official code,
pinned runtime, first installation, both GPU leases): 8 processes per split, every recording exactly once. It compares every
reference and hypothesis file with the stored single-process run (per-recording SHA-256 recorded by
tools/dixtral_asr_runs.native_group).
Writes evidence/inputs/dixtral-launcher-control-<scored run>.json:
- passed: every file equal;
- whole_condition: every recording of the split decoded exactly once.
Not tested here: the cross-process gather of an 8-GPU run, which only collects outputs.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dixtral_asr_runs import base, root, datasets, native_group, roster, run_paths, sha  # noqa: E402

RANKS, BATCH = 8, 2
protocol = json.loads((base/'evidence/inputs/dixtral-asr-protocol.json').read_bytes())
for key in sys.argv[1:]:
    spec = protocol['table_3'][datasets[key]]
    manifest = root/'data/manifests'/spec['manifest']
    assert sha(manifest) == spec['cutset_sha256']
    cuts = roster(manifest)
    stored_folder, environment = run_paths(key, False, True)
    stored = json.loads((stored_folder/'score.json').read_bytes())
    stored_hashes = {}
    for group in stored['groups']:
        stored_hashes.update(json.loads((stored_folder/group['attempt']/'completed.json').read_bytes())['transcript_sha256'])
    batches = [cuts[i:i + BATCH] for i in range(0, len(cuts), BATCH)]
    out = root/'outputs'/f'dixtral-launcher-control-{stored_folder.name}'
    env = dict(os.environ, DIXTRAL_PYTHON=str(environment/'bin/python'), OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    ranks, decoded = [], {}
    started = time.time()
    for p in range(RANKS):
        shard = [c for b in batches[p::RANKS] for c in b]
        attempt = out/f'rank-{p}'/'attempt-001'
        if not (attempt/'completed.json').is_file():
            if attempt.exists():
                attempt = out/f'rank-{p}'/f'attempt-{len(list((out/f"rank-{p}").glob("attempt-*")))+1:03d}'
            attempt.mkdir(parents=True)
            with gzip.open(attempt/'reference.jsonl.gz', 'wt') as stream:
                for c in shard:
                    stream.write(json.dumps(c)+'\n')
            print(time.strftime('%H:%M:%S'), key, 'rank', p, len(shard), 'recordings', flush=True)
            with (attempt/'decode.log').open('x') as log:
                code = subprocess.run(['flock', str(root/'large-gpu.lock'), 'flock', str(root/'dicow-second-gpu.lock'), 'bash',
                                       str(base/'recipes/dixtral_asr.sh'), str(attempt/'reference.jsonl.gz'), str(attempt)],
                                      env=env, stdout=log, stderr=subprocess.STDOUT).returncode
            if code:
                (attempt/'failed.json').write_text(json.dumps(dict(returncode=code))+'\n')
                ranks.append(dict(rank=p, failed=True, returncode=code))
                continue
            result = native_group(attempt, shard, protocol['checkpoint_revision'], environment)
            (attempt/'completed.json').write_text(json.dumps(result, indent=2)+'\n')
        result = json.loads((attempt/'completed.json').read_bytes())
        for uid, hashes in result['transcript_sha256'].items():
            assert uid not in decoded, f'{uid} decoded twice'
            decoded[uid] = hashes
        same = sum(stored_hashes.get(u) == h for u, h in result['transcript_sha256'].items())
        ranks.append(dict(rank=p, recordings=result['recordings'], identical_recordings=same, attempt=str(attempt),
                          official=dict(outputs=str(attempt/'decode'), log=str(attempt/'decode.log'), python=str(environment/'bin/python')),
                          modified=dict(outputs=str(stored_folder)), cp_errors=result['counts']['cp_errors']))
    whole = set(decoded) == set(stored_hashes) and len(decoded) == len(cuts)
    differing = sorted(u for u in decoded if decoded[u] != stored_hashes.get(u))
    record = dict(split=key, scored_run=stored_folder.name, ranks=ranks, recordings=len(decoded), condition_recordings=len(cuts),
                  whole_condition=whole, differing_recordings=differing[:50], n_differing=len(differing),
                  passed=whole and not differing and not any(r.get('failed') for r in ranks), started_unix=started,
                  sharding=dict(ranks=RANKS, per_device_eval_batch_size=BATCH, rule='rank p decodes batches p, p+8, ... of consecutive pairs'),
                  tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (base/'evidence/inputs'/f'dixtral-launcher-control-{stored_folder.name}.json').write_text(json.dumps(record, indent=1)+'\n')
    print(key, 'recordings', len(decoded), '/', len(cuts), 'differing', len(differing), 'passed', record['passed'], flush=True)
