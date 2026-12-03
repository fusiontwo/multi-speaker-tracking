"""Small offline fixtures for Gemma input routing and all-or-nothing publication."""
import contextlib
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
RECIPE = HERE.parents[1] / 'recipes/phasecoder_llm_20261202'
sys.path.insert(0, str(RECIPE))
import pllm_gemma_run as R


def rejected(fn):
    try:
        fn()
    except (ValueError, FileNotFoundError, KeyError):
        return
    raise AssertionError('invalid input was accepted')


def disk():
    totals = {}
    for stage in ('download', 'train', 'eval', 'controls', 'publication'):
        args = [stage, HERE, 15_740_000_000, 4_000_000_000] if stage == 'download' else [stage, HERE]
        with contextlib.redirect_stdout(io.StringIO()) as log:
            with patch.object(R.shutil, 'disk_usage') as usage:
                usage.return_value.free = 10**12
                R.preflight(*args)
                report = json.loads(log.getvalue())
                assert report['budget']['capture'] == 31_000_000_000
                needed = report['needed']
                usage.return_value.free = needed
                R.preflight(*args)
                usage.return_value.free -= 1
                rejected(lambda: R.preflight(*args))
                totals[stage] = needed
    return totals


def publication(tmp):
    items, scenes, rows = [], {}, []
    for i in range(6):
        sid = f'scene{i}'
        sc = scenes[sid] = dict(id=sid, sources=[], qa=[])
        for qi, ref in enumerate(['yes', 'no']):
            q = dict(task='T2', category='fixture', user=f'Question {qi}?', answer=ref)
            sc['qa'].append(q)
            items.append((sid, qi, q))
            rows.append(dict(id=sid, qa=qi, task='T2', category='fixture', user=q['user'], reference=ref,
                             prediction=ref, new_tokens=1, condition='sft', audio_id=sid, spatial_id=sid,
                             mono_sha='1'*64, projected_sha='2'*64, prompt_sha='3'*64))
    stage = tmp/'staged'
    plans = {('fixture','sft'): (scenes, items)}
    def path(off):
        return R.chunk_path(stage, 'fixture', 'sft', off)
    def binding(off):
        return ['fixture-run', 'fixture', 'sft', off]
    def seal(off):
        R.seal(path(off), binding(off), rows[off:off+2], items[off:off+2])
    def publish(scoring):
        R.publish(stage, plans, 'fixture-run', 2, scoring)
    def forbid(*args):
        raise AssertionError('a scorer was called before validation')
    # Arrival order differs from both spec order and lexical filename order.
    for off in [10, 4, 0, 8, 2]:
        seal(off)
    (path(0).parent/'.partial-uncommitted').write_bytes(b'{')
    rejected(lambda: publish(forbid))
    subset = items[6:8]
    for bad in [rows[6:7], [rows[6]]*2, rows[6:8][::-1], [dict(rows[6], qa=False), rows[7]],
                [dict(rows[6], condition='baseline'), rows[7]], [dict(rows[6], reference='oops'), rows[7]]]:
        rejected(lambda: R.seal(path(6), binding(6), bad, subset))
    seal(6)
    rejected(lambda: R.publish(stage, {**plans, ('second-split','sft'): (scenes, items)}, 'fixture-run', 2, forbid))
    seal(6)
    rejected(lambda: R.seal(path(6), binding(6), [dict(rows[6], prediction='different'),rows[7]], subset))
    valid = path(6).read_bytes()
    for key in (0,1,2,3):
        b = binding(6)
        b[key] = 'another' if key != 3 else 12
        path(6).unlink()
        different = [dict(r, condition='zero') for r in rows[6:8]] if key == 2 else rows[6:8]
        if key == 2:
            b[key] = 'zero'
        R.seal(path(6), b, different, subset)
        rejected(lambda: publish(forbid))
        path(6).write_bytes(valid)
    path(6).write_bytes(valid[:75])
    rejected(lambda: publish(forbid))
    path(6).write_bytes(valid)
    path(12).write_bytes(valid)
    rejected(lambda: publish(forbid))
    path(12).unlink()
    def fail_after_a(root, split, cond):
        assert len((root/f'eval/{cond}-{split}.jsonl').read_text().splitlines()) == 12
        (root/f'eval/score-A-{split}.json').write_text('{}')
        raise ValueError('injected failure between scorers')
    rejected(lambda: publish(fail_after_a))
    assert not (stage/'results').exists()
    publish(R.score_pair)
    final = stage/'results/sft/eval'
    lines = (final/'sft-fixture.jsonl').read_text().splitlines()
    assert [json.loads(l) for l in lines] == rows
    for label in ['A','B','AB']:
        assert 'sft' in json.loads((final/f'score-{label}-fixture.json').read_text())
    hashes = R.tree_hashes(stage/'results')
    publish(forbid)
    path(0).unlink()
    rejected(lambda: publish(forbid))
    assert hashes == R.tree_hashes(stage/'results')
    return dict(fixture_ids=12, arrival_offsets=[10,4,0,8,2,6], expected_offsets=list(range(0,12,2)),
                both_original_scorers=True, preserved_on_retry=True, sha256=R.sha(final/'sft-fixture.jsonl'))


def admission(tmp):
    model = tmp/'model'/('gemma-3n-E4B-it@'+'a'*40)
    model.mkdir(parents=True)
    files = {}
    for name in ['config.json','fixture.safetensors']:
        path = model/name
        path.write_bytes(b'fixture')
        files[name] = dict(size=7, sha256=R.sha(path), mtime_ns=path.stat().st_mtime_ns)
    R.install(model/'licensed-snapshot.json',R.encoded(dict(revision='a'*40, repo='google/gemma-3n-E4B-it', files=files)))
    (tmp/'plan.json').write_text('{}')
    with patch.object(R.C,'OUT',tmp):
        assert R.revision(model) == 'a'*40
        ck = dict(revision='a'*40, state=dict(done=True), plan={})
        R.check_completed(ck, 'a'*40)
        rejected(lambda:R.check_completed(dict(ck,state=dict(done=False)), 'a'*40))
        rejected(lambda:R.check_completed(ck, 'b'*40))
        rejected(lambda:R.check_completed(dict(ck,plan={'other':1}), 'a'*40))
        (model/'fixture.safetensors').write_bytes(b'partial')
        stat = (model/'fixture.safetensors').stat()
        os.utime(model/'fixture.safetensors',ns=(stat.st_atime_ns, files['fixture.safetensors']['mtime_ns']+10**9))
        rejected(lambda:R.revision(model))
    return dict(reject_changed_snapshot=True, reject_unfinished_wrong_revision_wrong_plan=True)


def inference(tmp):
    import numpy as np
    import torch
    import pllm_gemma3n as G
    import pllm_model as M
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    torch.set_num_threads(2)
    # Local random Gemma3n, reduced vocabulary with the same 188+188 soft-token layout.
    orig_config, orig_encode = G.tiny_config, G.encode_example
    def small():
        cfg = orig_config()
        cfg.text_config.vocab_size = 1024
        cfg.text_config.vocab_size_per_layer_input = cfg.vision_config.vocab_offset = 768
        cfg.audio_config.vocab_offset = cfg.eoa_token_id = 896
        cfg.boa_token_id, cfg.audio_token_id = 600, 897
        return cfg
    def encode(*args):
        prompt, answer = orig_encode(*args)
        remap = {256000:600, 262273:897, 262272:896}
        return [remap.get(x,x) for x in prompt], answer
    data, controls = tmp/'data', tmp/'controls'
    data.mkdir()
    controls.mkdir()
    scenes = []
    for i in range(2):
        src = dict(az=10, polar=90, dist=1.7, text='one', dropped=False, member=f'clip{i}', start=0, n=4096)
        src2 = dict(src, az=110, text='two')
        queries = [dict(task=t, user=t+' query', answer='one', category='fixture') for t in ('T1','T2','T3')]
        queries.append(dict(task='T4', user='original query', answer='[one]', category='fixture', target_source=0))
        scenes.append(dict(id=str(i), n_samples=8192, sources=[src, src2], qa=queries))
    (data/'specs-fixture.jsonl').write_bytes(b''.join(R.encoded(sc) for sc in scenes))
    rotated = [dict(sc, qa=[dict(q, answer='rotated') for q in sc['qa'][:3]]) for sc in scenes]
    (data/'specs-fixturesub-rot90.jsonl').write_bytes(b''.join(R.encoded(sc) for sc in rotated))
    index = {str(i): dict(offset=2*i, K=1) for i in range(2)}
    (controls/'index-fixture-rot90.json').write_bytes(R.encoded(index))
    np.save(controls/'emb-fixture-rot90.npy', np.full((4,256),3,np.float16))
    class Store:
        def __init__(self, split):
            self.E = np.repeat(np.array([[1],[1],[2],[2]], dtype=np.float16),256,axis=1)
            self.index = index
        def eval_mono(self, sid):
            return np.random.default_rng(int(sid)+3).normal(0,0.03,8192).astype(np.float32)
        spatial = M.Store.spatial
    prompts = {k:dict(v, system=k) for k,v in R.C.PROMPTS.items()}
    outputs = {}
    with (patch.object(G,'tiny_config',small), patch.object(G,'SPATIAL_PH',868),
          patch.object(G,'encode_example',encode), patch.object(M,'Store',Store),
          patch.object(M,'load',side_effect=AssertionError('Granite loader called')),
          patch.object(R.C,'OUT',tmp), patch.object(R.C,'PROMPTS',prompts)):
        model, *_ = G.load_backbone('tiny','cpu',True)
        S = G.SpatialGemma3n(model)
        ck = tmp/'random-adapter.pt'
        torch.save(dict(state=dict(done=True), proj=S.proj.state_dict(),
                        lora={k:p for k,p in model.model.language_model.named_parameters() if p.requires_grad}), ck)
        cls = type(model).__name__
        assert cls == 'Gemma3nForConditionalGeneration'
        del S, model
        for cond in R.CONDITIONS:
            path = tmp/f'{cond}.jsonl'
            args = ['--model-dir','tiny','--device','cpu','--ple-on-cpu','--split','fixture','--condition',cond,
                    '--limit','4' if cond not in ('rotate90','query') else ('3' if cond=='rotate90' else '1'),
                    '--max-new','2','--out',str(path)]
            if cond != 'baseline':
                args += ['--ckpt',str(ck), '--checkpoint-sha',R.sha(ck)]
            with contextlib.redirect_stdout(io.StringIO()):
                G.cmd_eval(args)
            outputs[cond] = [json.loads(l) for l in path.read_text().splitlines()]
    reference = outputs['sft']
    zeros = hashlib.sha256(np.zeros((188,64),np.float32).tobytes()).hexdigest()
    for cond, records in outputs.items():
        for r in records:
            base = reference[r['qa']]
            assert r['condition'] == cond
            assert (r['mono_sha'] != base['mono_sha']) == (cond == 'different_audio')
            assert (r['prompt_sha'] != base['prompt_sha']) == (cond in ('query','baseline'))
            assert (r['projected_sha'] != base['projected_sha']) == (cond in ('zero','shuffle','rotate90','baseline'))
            if cond == 'zero':
                assert r['projected_sha'] == zeros
            if cond == 'query':
                assert r['reference'] == '[two]' and r['qa'] == 3
            if cond == 'rotate90':
                assert r['reference'] == 'rotated'
    return dict(backbone=cls, device='cpu', max_new=2, generations={k:len(v) for k,v in outputs.items()},
                post_projection_zero=True, prompt_audio_spatial_hash_checks=True)


def main():
    counts = {split:{c:dict(Counter(q['task'] for _,_,q in R.cases(R.C.OUT, split, c)[1]))
                     for c in ['sft','rotate90','query']} for split in ('test','rsl')}
    import numpy as np
    donor_counts, rotated_index_ids = {}, {}
    for split in ('test', 'rsl'):
        scenes, items = R.cases(R.C.OUT, split, 'different_audio')
        mapping = R.donors(items, scenes)
        donor_counts[split] = len(mapping)
        _, rotations = R.cases(R.C.OUT, split, 'rotate90')
        index = json.loads((R.C.OUT/f'controls/index-{split}-rot90.json').read_text())
        embedding = np.load(R.C.OUT/f'controls/emb-{split}-rot90.npy', mmap_mode='r')
        assert embedding.shape[1] == 256
        for sid, _, _ in rotations:
            offset, k = index[sid]['offset'], index[sid]['K']
            assert 0 <= offset and 0 < k <= 188 and offset+k < len(embedding)
        rotated_index_ids[split] = len(rotations)
        _, queries = R.cases(R.C.OUT, split, 'query')
        for sid, qi, q in queries:
            orig = scenes[sid]['qa'][qi]
            assert q['user'] != orig['user'] and q['answer'] != orig['answer']
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        with patch.dict(os.environ, {'HF_HOME':str(tmp/'hf'), 'HF_TOKEN_PATH':str(tmp/'hf'/'unused')}):
            evidence = dict(scope='CPU fixtures and read-only spec counts', required_disk_fixture_bytes=disk(),
                            admission=admission(tmp), publication=publication(tmp), inference=inference(tmp),
                            local_manifest_counts=counts, different_audio_derangement_ids=donor_counts,
                            local_rotation_index_ids=rotated_index_ids)
    print(json.dumps(evidence,indent=2))


if __name__=='__main__':
    main()
