"""Measure source-position grounding with a fixed room, array, prompt and original mono utterances."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1]/'recipes/phasecoder_llm_20261202')]
import pllm_common as C
from gemma_full_development import LIMIT, check_reply, read, sha, tensor_digest

SPECS = C.OUT/'data/specs-val.jsonl'
FEATURES = C.OUT/'gemma-runs/sprint-source-exchange'
INPUTS = HERE/'gemma-source-exchange.json'
MODES = ('original', 'exchanged')


def answer(question, sources):
    task = question['task']
    if task in ('T1','T3'):
        return (C.answer_t1 if task == 'T1' else C.answer_t3)(sources)
    category = question['category']
    if task == 'T2':
        if category not in ('Multi speaker distance closer','Multi speaker distance further'):
            return None
        closer = sources[0]['dist'] < sources[1]['dist']
        return 'yes' if closer == category.endswith('closer') else 'no'
    if category.startswith('Area '):
        region = {'left': C.is_left, 'right': C.is_right, 'front': C.is_front, 'back': C.is_back}
        candidates = [s for s in sources if region[category.split()[-1]](s['az'])]
        return C.answer_t4(candidates[0]) if len(candidates) == 1 else None
    if category.startswith('Distance comparison'):
        ordered = sorted(sources, key=lambda s: s['dist'])
        return C.answer_t4(ordered[0 if category.endswith('closer') else 1])
    if category.startswith('Azimuth comparison'):
        ordered = sorted(sources, key=lambda s: C.leftness(s['az']))
        return C.answer_t4(ordered[1 if category.endswith('left') else 0])
    return None


def place(scene, exchanged):
    sources = scene['sources']
    placed = []
    mics = scene['mics_rel']
    origin = [c + math.fsum(m[axis] for m in mics)/len(mics)
              for axis,c in enumerate(scene['array_center'])]
    for i, speaker in enumerate(sources):
        position = sources[1-i if exchanged else i]['pos']
        x,y,z = (v-c for v,c in zip(position,origin,strict=True))
        elevation = math.degrees(math.atan2(z, math.hypot(x,y)))
        location = dict(az=math.degrees(math.atan2(y,x)) % 360, elev=elevation, polar=90-elevation,
                        dist=math.hypot(x,y,z))
        if not exchanged:
            for key, value in location.items():
                assert math.isclose(speaker[key], value, abs_tol=1e-9)
        placed.append(speaker | location | {'pos': position})
    return dict(scene, sources=placed)


def roster():
    selected = []
    counts = Counter()
    for scene in sorted(map(json.loads, SPECS.read_text().splitlines()), key=lambda s:s['id']):
        sources = scene['sources']
        if len(sources) != 2 or any(s['dropped'] for s in sources):
            continue
        if C.snap_az(sources[0]['az']) == C.snap_az(sources[1]['az']):
            continue
        assert sources[0]['start'] + sources[0]['n'] == sources[1]['start']
        assert sources[0]['spk'] != sources[1]['spk']
        pair = [place(scene, change) for change in (False,True)]
        for qi, question in enumerate(scene['qa']):
            task = question['task']
            refs = [answer(question, rendition['sources']) for rendition in pair]
            if counts[task] < 4 and None not in refs and refs[0] != refs[1]:
                assert refs[0] == question['answer']
                selected.append((scene['id'], qi, question, pair, refs))
                counts[task] += 1
    assert counts == {'T1':4, 'T2':3, 'T3':4, 'T4':4}
    return selected


def array_digest(array):
    import numpy as np
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def prepare():
    import numpy as np
    import pllm_render as render
    import pyroomacoustics as pra
    pra.constants.set('num_threads', 1)
    render.BATCH = 4
    encoder = render.Encoder()
    binding = read(HERE.parent/'completion-20261203/gemma/spatial-binding.json')
    assert encoder.backend == 'cpu' and encoder.digest == binding['restored_encoder_state']
    index = read(SPECS.with_name('index-val.json'))
    archived = np.load(SPECS.with_name('emb-val.npy'), mmap_mode='r')
    FEATURES.mkdir(parents=True, exist_ok=True)
    receipts = {}
    for sid, qi, question, renditions, refs in roster():
        records = {}
        features = {}
        for mode, scene in zip(MODES, renditions, strict=True):
            mono = np.zeros(scene['n_samples'], np.float32)
            for speaker in scene['sources']:
                start, n = speaker['start'], speaker['n']
                mono[start:start+n] = render.read_dry(speaker['utt'],n)
            physical, wave = render.render(json.dumps(scene))
            windows = np.concatenate((render.windows(wave),np.zeros((1,C.WIN,8),np.float32)))
            mpe = encoder.mic_emb(scene['mics_rel'])
            parts = [encoder.run(windows[i:i+render.BATCH],mpe)[0] for i in range(0,len(windows),render.BATCH)]
            spatial = np.concatenate(parts).astype(np.float16)
            k = len(spatial)-1
            assert spatial.shape == (index[sid]['K'] + 1, 256) and np.isfinite(spatial).all()
            padded = np.repeat(spatial[-1:],C.N_SPATIAL,axis=0)
            padded[:k] = spatial[:-1]
            features[mode] = padded
            records[mode] = dict(dry_mono=array_digest(mono), wave=array_digest(wave), mic_embedding=array_digest(mpe),
                                 source_positions=[s['pos'] for s in scene['sources']], gains=physical['gains'],
                                 windows=k, spatial=array_digest(padded), silence=array_digest(spatial[-1]))
        a, b = (records[m] for m in MODES)
        for field in ('dry_mono','mic_embedding','silence','windows'):
            assert a[field] == b[field]
        assert a['source_positions'][::-1] == b['source_positions']
        assert a['wave'] != b['wave'] and a['spatial'] != b['spatial']
        k = a['windows']
        assert np.array_equal(features['original'][k:], features['exchanged'][k:])
        assert not np.array_equal(features['original'][:k], features['exchanged'][:k])
        path = FEATURES/f'{sid}.npz'
        if path.exists():
            with np.load(path) as saved:
                assert all(np.array_equal(saved[m], features[m]) for m in MODES)
        else:
            temp = path.with_suffix('.pending')
            with temp.open('wb') as stream:
                np.savez(stream, **features)
            temp.replace(path)
        offset = index[sid]['offset']
        native = archived[offset:offset + k + 1]
        assert native.shape == (k + 1, 256) and np.isfinite(native).all()
        original = features['original'][:k].astype(np.float32)
        exchanged = features['exchanged'][:k].astype(np.float32)
        reference = dict(active_windows=k, stored_spatial_sha256=array_digest(native),
                         active_native_mean_abs=float(np.abs(original - native[:k]).mean()),
                         active_exchange_mean_abs=float(np.abs(exchanged - original).mean()),
                         stored_silence_bit_equal=array_digest(native[-1]) == a['silence'],
                         stored_silence_max_abs=float(np.abs(native[-1].astype(np.float32)
                             - features['original'][k].astype(np.float32)).max()),
                         native_gain_max_abs=max(abs(x-y) for x,y in zip(a['gains'],index[sid]['gains'],strict=True)))
        receipts[sid] = dict(qa=qi, task=question['task'], question=question['user'], reference=refs,
                             archived_native=reference,
                             bundle_sha256=sha(path), renditions=records)
        print(sid,k,flush=True)
    receipt = dict(split='val', specs_sha256=sha(SPECS), frozen_encoder=encoder.digest, cases=receipts)
    temp = INPUTS.with_suffix('.pending')
    temp.write_text(json.dumps(receipt, indent=2, allow_nan=False)+'\n')
    temp.replace(INPUTS)


def check_inputs():
    """Reopen saved features and decode both chronological utterances with independent FFmpeg."""
    import subprocess
    import numpy as np
    receipt = read(INPUTS)
    assert receipt['specs_sha256'] == sha(SPECS)
    scenes = {s['id']:s for s in map(json.loads,SPECS.read_text().splitlines())}
    banks = np.load(SPECS.with_name('emb-val.npy'),mmap_mode='r')
    index = read(SPECS.with_name('index-val.json'))
    counts = Counter()
    valid_tokens = 0
    for sid, case in receipt['cases'].items():
        scene = scenes[sid]
        question = scene['qa'][case['qa']]
        counts[question['task']] += 1
        assert (question['task'],question['user'],question['answer']) == (
            case['task'],case['question'],case['reference'][0])
        mono = np.zeros(scene['n_samples'],np.float32)
        positions = []
        for source in scene['sources']:
            assert not source['dropped']
            pcm = subprocess.check_output(['ffmpeg','-nostdin','-v','error','-i',str(C.LIBRI/source['utt']),
                                           '-f','f32le','-c:a','pcm_f32le','pipe:1'])
            samples = np.frombuffer(pcm,dtype='<f4')[:source['n']]
            start = source['start']
            mono[start:start+len(samples)] = samples
            positions.append(source['pos'])
        a,b = (case['renditions'][m] for m in MODES)
        assert case['reference'][0] != case['reference'][1]
        assert a['source_positions'] == positions and b['source_positions'] == positions[::-1]
        assert a['dry_mono'] == b['dry_mono'] == array_digest(mono)
        assert a['mic_embedding'] == b['mic_embedding'] and a['wave'] != b['wave']
        path = FEATURES/f'{sid}.npz'
        assert sha(path) == case['bundle_sha256']
        with np.load(path) as data:
            original, exchanged = (data[m] for m in MODES)
        k = (len(mono)+C.HOP-1)//C.HOP
        assert k == a['windows'] == b['windows'] == index[sid]['K']
        valid_tokens += k
        assert original.shape == exchanged.shape == (C.N_SPATIAL,256)
        assert np.isfinite(original).all() and np.isfinite(exchanged).all()
        assert array_digest(original) == a['spatial'] and array_digest(exchanged) == b['spatial']
        assert a['silence'] == b['silence'] == array_digest(original[k])
        assert np.array_equal(original[k:],exchanged[k:]) and np.all(original[k:] == original[k])
        assert np.any(original[:k] != exchanged[:k])
        i = index[sid]['offset']
        stored = banks[i:i+k+1]
        assert array_digest(stored) == case['archived_native']['stored_spatial_sha256']
        active = original[:k].astype('f4')
        ref_error = float(np.abs(active-stored[:k].astype('f4')).mean())
        swap_error = float(np.abs(active-exchanged[:k].astype('f4')).mean())
        assert ref_error == case['archived_native']['active_native_mean_abs']
        assert swap_error == case['archived_native']['active_exchange_mean_abs']
    assert counts == dict(T1=4,T2=3,T3=4,T4=4) and valid_tokens == 1190
    print(f'{sum(counts.values())} physical pairs, {valid_tokens} aligned active tokens')


def evaluate(store, step, ck, acoustic, tokens, generate_reply, seal, should_stop, frontend, audio_config):
    import numpy as np
    import torch
    from gemma_t1_controls import archive_checkpoint
    from paired_verdict import pair
    digest = archive_checkpoint(ck, step)
    inputs = read(INPUTS)
    assert inputs['specs_sha256'] == sha(SPECS)
    folder = ck.parent/f'source-exchange-{step}'
    folder.mkdir(exist_ok=True)
    stride = math.prod(v[0] for v in audio_config.sscp_conv_stride_size) * audio_config.conf_reduction_factor
    assert frontend.sampling_rate == C.FS and frontend.hop_length * stride == C.HOP
    scores = {}
    predictions = {}
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for sid, qi, question, _, refs in roster():
            rec = inputs['cases'][sid]
            assert question == store.scenes[sid]['qa'][qi] and refs == rec['reference'] and qi == rec['qa']
            path = FEATURES/f'{sid}.npz'
            assert rec['bundle_sha256'] == sha(path)
            dry = acoustic(store,sid)
            valid = dry[1][0,::stride]
            count = rec['renditions']['original']['windows']
            expected_mask = torch.arange(C.N_SPATIAL,device=valid.device) < count
            assert torch.equal(valid,expected_mask)
            prompt,_ = tokens(question,refs[0])
            assert array_digest(store.dry_mono(sid)) == rec['renditions']['original']['dry_mono']
            fixed = dict(checkpoint=digest,step=step,id=sid,task=question['task'],qa=qi,inputs=sha(INPUTS),
                         bundle_sha256=rec['bundle_sha256'], time_hop_samples=C.HOP, valid_soft_tokens=count,
                         prompt=tensor_digest(prompt),
                         audio_features=tensor_digest(dry[0]),audio_mask=tensor_digest(dry[1]))
            pair_rows = []
            with np.load(path) as bundle:
                for mode,ref in zip(MODES,refs,strict=True):
                    if should_stop():
                        raise SystemExit(75)
                    target = folder/f'{sid}-{mode}.json'
                    expected = dict(**fixed,mode=mode,reference=ref)
                    if not target.exists():
                        reply = generate_reply(prompt,torch.from_numpy(bundle[mode].astype('f4'))[None].cuda(),
                                               dry,limit=LIMIT,save_ids=True)
                        row = dict(**expected,prediction=reply['text'],ended=reply['ended'],ids=reply['ids'])
                        check_reply(row)
                        seal(target,row)
                    row = read(target)
                    assert all(row[k] == v for k,v in expected.items())
                    check_reply(row)
                    pair_rows.append(row)
                    predictions[target.name] = sha(target)
            scores[sid] = pair(question['task'],*pair_rows)
    seal(folder/'complete.json', dict(checkpoint=digest,step=step,inputs=sha(INPUTS),rows=predictions,scores=scores))


def verify(step, destination):
    from gemma_development import task_fields, transcription
    sys.path.insert(0, str(HERE.parent/'completion-20261203/gemma'))
    from paired_verdict import pair
    from gemma_full_development import TRAIN
    folder = TRAIN/f'source-exchange-{step}'
    marker = read(folder/'complete.json')
    inputs = read(INPUTS)
    checkpoint = sha(TRAIN/'checkpoints'/f't1-first-{step:05d}.pt')
    assert marker['checkpoint'] == checkpoint and marker['step'] == step and marker['inputs'] == sha(INPUTS)
    assert inputs['specs_sha256'] == sha(SPECS)
    panels = {task:[] for task in ('T1','T2','T3','T4')}
    hits = Counter()
    changed = Counter()
    examined = {}
    for sid, qi, question, _, refs in roster():
        task = question['task']
        case = inputs['cases'][sid]
        assert (case['task'],case['question'],case['qa'],case['reference']) == (task,question['user'],qi,refs)
        rows = []
        for mode, ref in zip(MODES,refs,strict=True):
            path = folder/f'{sid}-{mode}.json'
            row = read(path)
            expected = dict(step=step, id=sid, qa=qi, task=task, mode=mode, reference=ref,
                            checkpoint=checkpoint, inputs=marker['inputs'], bundle_sha256=case['bundle_sha256'],
                            time_hop_samples=C.HOP, valid_soft_tokens=case['renditions']['original']['windows'])
            assert all(row[k] == v for k,v in expected.items())
            check_reply(row)
            examined[path.name] = sha(path)
            rows.append(row)
        a,b = rows
        assert all(a[k] == b[k] for k in ('prompt','audio_features','audio_mask'))
        score = pair(task,a,b)
        assert score == marker['scores'][sid]
        hits[task] += score['strictly_prefers_own_on_both']
        changed[task] += a['prediction'] != b['prediction']
        panels[task].append(dict(reference=refs,generated=[
            dict(text=row['prediction'],ended=row['ended']) for row in rows]))
    assert examined == marker['rows']
    results = {}
    for task, panel in panels.items():
        results[task] = dict(cases=len(panel), paired_hits=hits[task], text_changed=changed[task],
                             fields=task_fields(task,panel), ended=sum(g['ended'] for p in panel for g in p['generated']))
        if task in ('T3','T4'):
            results[task]['transcription'] = transcription(task,panel)
    pending = destination.with_suffix('.pending')
    pending.write_text(json.dumps(dict(step=step,checkpoint=checkpoint,inputs=marker['inputs'],tasks=results),
                                  indent=2,allow_nan=False)+'\n')
    pending.replace(destination)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--verify', type=int, choices=(8000,11000))
    action.add_argument('--check-inputs', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.verify:
        if not args.output:
            parser.error('--verify requires --output')
        verify(args.verify,args.output)
    elif args.check_inputs:
        check_inputs()
    else:
        prepare()
