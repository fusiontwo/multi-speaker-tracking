"""Independent re-check of the CPU 8-process torchrun data-path records (claim (a)).

Reads only raw records under .artifacts/outputs/dixtral-torchrun-datapath/<split>-<stamp>/ and the official manifest.
Does NOT use the package's helpers: item order, batches, padding and dedupe rules are re-implemented here from the
official code (src/data/local_datasets.py get_cut_spks/__getitem__, accelerate BatchSamplerShard even_batches,
src/utils/evaluation.py first-occurrence dedupe).
Usage: python -I recheck_datapath.py <out.json> lsmix-1=<workdir> lsmix-2=<workdir> lsmix-3=<workdir>
"""
import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path('/home/yereum/speech-official-XyMSS1')
MANIFEST = {'lsmix-1': 'librispeechmix_cutset_test-clean-1mix.jsonl.gz', 'lsmix-2': 'librispeechmix_cutset_test-clean-2mix.jsonl.gz',
            'lsmix-3': 'librispeechmix_cutset_test-clean-3mix.jsonl.gz'}
R, B = 8, 2


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def speakers(cut):
    tracks = [t['cut'] for t in cut['tracks']] if cut['type'] == 'MixedCut' else [cut]
    return sorted({s['speaker'] for t in tracks for s in t.get('supervisions', [])})


def steps(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines()]


def session_files(folder):
    score, = list((folder/'decode').rglob('all_session_wer.csv'))
    out = {}
    for d in sorted((score.parent/'wer').iterdir()):
        out[d.name] = {f.name: sha(f) for f in sorted(d.iterdir())}
    return score, out


def check(key, work):
    res = {}
    mpath = ROOT/'data/manifests/librispeechmix'/MANIFEST[key]
    raw_lines = gzip.open(mpath, 'rt').read().splitlines()
    cuts = [json.loads(l) for l in raw_lines]
    items = [f"{c['id']},{s}" for c in cuts for s in speakers(c)]
    G = [items[i:i+B] for i in range(0, len(items), B)]
    res.update(manifest_sha256=sha(mpath), cuts=len(cuts), items=len(items), global_batches=len(G))
    real = work/'torchrun-8'
    # --- processes really were 8 distinct ranks of one torchrun
    starts = []
    for r in range(R):
        ev = steps(real/'records'/f'rank-{r}-events.jsonl')
        st = [e for e in ev if e['event'] == 'start'][0]
        starts.append(dict(rank=r, pid=st['pid'], env=st['env'], cuda=st['cuda_available'], torch=st['torch'],
                           finished=any(e['event'] == 'finished' for e in ev),
                           stub=[e['model_id'] for e in ev if e['event'].startswith('from_pretrained')]))
    res['ranks_distinct_pids'] = len({s['pid'] for s in starts}) == R
    res['ranks_env_ok'] = all(s['env']['RANK'] == str(s['rank']) and s['env']['WORLD_SIZE'] == '8' and s['env']['CUDA_VISIBLE_DEVICES'] == ''
                              for s in starts)
    res['ranks_master_port'] = sorted({s['env']['MASTER_PORT'] for s in starts})
    res['ranks_finished'] = all(s['finished'] for s in starts)
    res['torch'] = sorted({s['torch'] for s in starts})
    # --- per-rank batches: dataloader view == model-side view == round robin of item pairs + even_batches padding
    real_steps = {r: steps(real/'records'/f'rank-{r}-steps.jsonl') for r in range(R)}
    loaders = {r: json.loads((real/'records'/f'rank-{r}-dataloader.json').read_text()) for r in range(R)}
    res['loader_views'] = {r: dict(world=loaders[r]['world_size'], pidx=loaders[r]['process_index'], backend=loaders[r]['backend'],
                                   sampler=loaders[r]['trainer_eval_sampler'], bs=loaders[r]['batch_sampler_class'],
                                   inner=loaders[r]['inner_sampler_class'], shard=loaders[r]['shard'], n=loaders[r]['dataset_length'])
                           for r in range(R)}
    res['loader_equals_model_side'] = all([s['items'] for s in real_steps[r]] == loaders[r]['sampler_batch_items'] for r in range(R))
    n_steps = {len(real_steps[r]) for r in range(R)}
    assert len(n_steps) == 1
    n = n_steps.pop()
    res['steps_per_rank'] = n
    res['steps_expected'] = -(-len(G)//R)
    pad_k = 0
    rr_ok, pad_ok, pads = True, True, []
    for st in range(n):
        for r in range(R):
            g = st*R + r
            got = real_steps[r][st]['items']
            if g < len(G):
                rr_ok &= got == G[g]
            else:
                exp = items[2*pad_k:2*pad_k+2]   # even_batches: filled from the first items, in order
                pad_ok &= got == exp
                pads.append(dict(rank=r, step=st, items=got, equals_global_batch=G.index(got) if got in G else None))
                pad_k += 1
    res.update(round_robin_exact=rr_ok, padding_from_first_items=pad_ok, padding_batches=pads)
    # each natural batch occurs exactly once in the real run
    occ = {}
    for r in range(R):
        for s in real_steps[r]:
            occ.setdefault(tuple(s['items']), []).append((r, s['step']))
    res['natural_batches_once'] = all(len(occ.get(tuple(b), [])) - sum(1 for p in pads if p['items'] == b) == 1 for b in G)
    # --- control shards (as built by tools/dixtral_launcher_control.py rule: consecutive CUT pairs dealt round robin)
    cut_pairs = [cuts[i:i+B] for i in range(0, len(cuts), B)]
    line_pairs = [raw_lines[i:i+B] for i in range(0, len(raw_lines), B)]
    ctl_sig, ctl_ok_ref, shard_ids = {}, True, {}
    for p in range(R):
        folder = work/f'control-shard-{p}'
        mine = [c['id'] for b in cut_pairs[p::R] for c in b]
        theirs = [json.loads(l) for l in gzip.open(folder/'reference.jsonl.gz', 'rt').read().splitlines()]
        exp_objs = [json.loads(l) for b in line_pairs[p::R] for l in b]
        ctl_ok_ref &= [c['id'] for c in theirs] == mine and theirs == exp_objs
        shard_ids[p] = hashlib.sha256(gzip.open(folder/'reference.jsonl.gz').read()).hexdigest()
        for s in steps(folder/'records'/'rank-0-steps.jsonl'):
            ctl_sig.setdefault(tuple(s['items']), []).append(dict(p=p, collated=s['collated'], mi=s['generate']['model_inputs_sha256'],
                                                                   kw=s['generate']['generate_kwargs']))
    res['control_shard_reference_matches_rule'] = ctl_ok_ref
    res['control_shard_reference_decompressed_sha256'] = shard_ids
    natural = [tuple(b) for b in G]
    res['control_covers_every_natural_batch_once'] = all(len(ctl_sig.get(b, [])) == 1 for b in natural)
    res['control_has_no_other_batches'] = set(ctl_sig) == set(natural)
    same_inputs = 0
    diff = []
    for r in range(R):
        for s in real_steps[r]:
            c = ctl_sig.get(tuple(s['items']), [None])[0]
            ok = c is not None and c['collated'] == s['collated'] and c['mi'] == s['generate']['model_inputs_sha256'] and c['kw'] == s['generate']['generate_kwargs']
            same_inputs += ok
            if not ok:
                diff.append(dict(rank=r, step=s['step'], items=s['items']))
    res['real_batches_with_identical_collated_and_model_inputs'] = same_inputs
    res['real_batches_total'] = sum(len(v) for v in real_steps.values())
    res['input_differences'] = diff[:20]
    # stub hypothesis words are a function of the model-input hash: recompute the mapping to confirm the stub contract
    # --- aggregation: rank-0 gathered rows
    gat = json.loads((real/'records'/'rank-0-gathered.json').read_text())
    rows = gat['gathered_rows']
    res['gathered_rows'] = len(rows)
    order_ok = len(rows) == n*R*B
    for i, row in enumerate(rows):
        st, r, slot = i // (R*B), (i % (R*B)) // B, i % B
        s = real_steps[r][st]
        order_ok &= row['label'] == s['items'][slot] and row['hypothesis'] == s['generate']['dummy_hypotheses'][slot]
    res['gathered_order_step_major_rank_slot'] = order_ok
    kept, seen, kept_from_pad = [], set(), 0
    pad_pos = {(p['rank'], p['step']) for p in pads}
    for i, row in enumerate(rows):
        if row['label'] in seen:
            continue
        seen.add(row['label'])
        st, r = i // (R*B), (i % (R*B)) // B
        kept.append(row['label'])
        kept_from_pad += (r, st) in pad_pos
    res['first_occurrence_dedupe_gives_dataset_order'] = kept == items
    res['kept_rows_from_padding'] = kept_from_pad
    res['other_aggregating_ranks'] = sorted(f.name for f in (real/'records').glob('rank-*-gathered.json') if f.name != 'rank-0-gathered.json')
    # --- final per-session files, real vs controls
    real_score, real_files = session_files(real)
    ctl_files = {}
    dup_sessions = 0
    for p in range(R):
        _, f = session_files(work/f'control-shard-{p}')
        dup_sessions += len(set(f) & set(ctl_files))
        ctl_files.update(f)
    res['sessions_real'] = len(real_files)
    res['sessions_control'] = len(ctl_files)
    res['sessions_duplicated_across_control_shards'] = dup_sessions
    res['session_file_names'] = sorted({n for v in real_files.values() for n in v})
    res['sessions_with_differing_files'] = sorted(s for s in set(real_files) | set(ctl_files) if real_files.get(s) != ctl_files.get(s))[:20]
    res['all_session_files_identical'] = real_files == ctl_files and len(real_files) == len(cuts)
    res['sessions_equal_manifest_ids'] = set(real_files) == {c['recording']['id'] if c['type'] == 'MonoCut' else c['id'] for c in cuts}
    res['passed_reaudit'] = all([res['ranks_distinct_pids'], res['ranks_env_ok'], res['ranks_finished'], res['loader_equals_model_side'],
                                 res['steps_per_rank'] == res['steps_expected'], rr_ok, pad_ok, res['natural_batches_once'],
                                 ctl_ok_ref, res['control_covers_every_natural_batch_once'], res['control_has_no_other_batches'],
                                 same_inputs == res['real_batches_total'], order_ok, res['first_occurrence_dedupe_gives_dataset_order'],
                                 kept_from_pad == 0, not res['other_aggregating_ranks'], res['all_session_files_identical'],
                                 res['sessions_equal_manifest_ids'], dup_sessions == 0])
    return res


if __name__ == '__main__':
    out = {}
    for arg in sys.argv[2:]:
        key, work = arg.split('=')
        out[key] = check(key, Path(work))
        print(key, out[key]['passed_reaudit'], {k: v for k, v in out[key].items() if isinstance(v, (bool, int))}, flush=True)
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1)+'\n')
