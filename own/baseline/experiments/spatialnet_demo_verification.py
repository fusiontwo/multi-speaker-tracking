"""Choose between two published separator streams using acoustic speaker similarity."""
import hashlib
import json
import os
from pathlib import Path
import platform
import time

from evaluation.io import digest, read_jsonl, write_jsonl

M = Path('results/metrics')
DEMO = M / 'spatialnet_author_demos'
OUT = M / 'spatialnet_demo_verification'
CONFIG = Path('configs/spatialnet_demo_verification.json')


def solo_segment(start, end, occupied, guard, length):
    """Earliest interior segment outside every occupied interval, on the recording clock."""
    cursor = start + guard
    stop = end - guard
    for left, right in sorted(occupied):
        left, right = left - guard, right + guard
        if right <= cursor or left >= stop:
            continue
        if left - cursor >= length:
            return cursor, cursor + length
        cursor = max(cursor, right)
    if stop - cursor >= length:
        return cursor, cursor + length
    return None


def enroll(case, session, queries, inputs, cfg):
    turns = session['utterances']
    anchor = next(u for u in turns if u['utterance_id'] == case['manifest_utterance_id'])
    guard, length = cfg['guard_seconds'], cfg['enrollment_seconds']
    published = {q['source_id'] for q in queries}
    excluded = [(u['start'], u['end']) for u in turns if u['source_utterance_id'] in published]
    other = [(u['start'], u['end']) for u in turns if u['speaker'] != anchor['speaker']]
    for u in sorted(turns, key=lambda v: (v['start'], v['utterance_id'])):
        if (u['speaker'] != anchor['speaker'] or u['end'] > anchor['start'] - guard
                or u['source_utterance_id'] in published):
            continue
        clip = solo_segment(u['start'], u['end'], other + excluded, guard, length)
        if clip is None:
            continue
        native = inputs[u['utterance_id']]
        first = round((clip[0] - u['start']) * cfg['sampling_rate'])
        frames = round(length * cfg['sampling_rate'])
        if first < 0 or first + frames > native['frames']:
            raise ValueError('Enrollment exceeds original utterance file')
        return dict(utterance=u['utterance_id'], source_id=u['source_utterance_id'],
                    speaker=u['speaker'], session=case['session'], recording_start=clip[0],
                    recording_end=clip[1], anchor_start=anchor['start'], path=native['path'],
                    start_sample=first, frames=frames, original_sha256=digest(native['path']))
    return None


def main():
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    import speechbrain
    from speechbrain.inference.speaker import SpeakerRecognition

    torch.set_num_threads(2)
    torch.manual_seed(2026)
    cfg = json.loads(CONFIG.read_text())
    hub = Path(os.environ.get('HF_HUB_CACHE', Path.home() / '.cache/huggingface/hub'))
    weights = hub / ('models--' + cfg['model'].replace('/', '--')) / 'snapshots' / cfg['revision']
    if digest(weights/'embedding_model.ckpt') != cfg['embedding_sha256']:
        raise ValueError('ECAPA model differs from the registered public revision')
    OUT.mkdir(exist_ok=True)
    matched = read_jsonl(DEMO/'matched.jsonl')
    sessions = {s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    inputs = {r['manifest_utterance_id']:r for split in ['dev','test']
              for r in read_jsonl(M/f'libricss_original_asr_{split}'/'inputs.jsonl')}
    plan = []
    for case in matched:
        selection = enroll(case, sessions[case['session']], matched, inputs, cfg)
        plan.append(dict(case=case, enrollment=selection))
    write_jsonl(OUT/'enrollment.jsonl', plan)
    protocol = dict(config_sha256=digest(CONFIG), enrollment_sha256=digest(OUT/'enrollment.jsonl'),
                    registered_sha256=digest(DEMO/'matched.jsonl'), source_sha256=digest(__file__),
                    model_files={p.name:digest(p) for p in weights.iterdir() if p.is_file()},
                    python=platform.python_version(), speechbrain=speechbrain.__version__,
                    torch=torch.__version__, torchaudio=torchaudio.__version__, seed=2026, threads=2, device='cpu')
    lock = OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text()) != protocol:
        raise ValueError('Frozen verification inputs changed')
    lock.write_text(json.dumps(protocol,indent=2)+'\n')
    done = OUT/'prediction_complete.json'
    if done.exists():
        receipt = json.loads(done.read_text())
        if receipt['protocol_sha256'] != digest(lock) or receipt['predictions_sha256'] != digest(OUT/'predictions.jsonl'):
            raise ValueError('Inconsistent verification results')
        return
    start = time.perf_counter()
    model = SpeakerRecognition.from_hparams(source=str(weights), savedir=str(OUT/'model_links'),
        overrides={'pretrained_path':str(weights)},run_opts={'device':'cpu'})
    startup = time.perf_counter() - start
    predicted = []
    for entry in plan:
        r, past = entry['case'], entry['enrollment']
        waves = {}
        if past:
            signal, rate = sf.read(past['path'], start=past['start_sample'], frames=past['frames'], always_2d=True, dtype='float32')
            if rate!=16000 or signal.shape!=(past['frames'],7):raise ValueError('Enrollment channel order/clock')
            waves['past']=signal[:,0]
        for method in ('author_raw','small_0','small_1','large_0','large_1'):
            p=DEMO/'crops'/('d'+str(r['example'])+'_'+r['key']+'_'+method+'.wav')
            y,rate=sf.read(p,dtype='float32')
            if rate!=16000 or y.shape!=(r['end']-r['start'],):raise ValueError('Test sample clock changed')
            waves[method]=y
        vectors={};times={};hashes={}
        with torch.inference_mode():
            for label,samples in waves.items():
                begin=time.perf_counter()
                vector=model.encode_batch(torch.from_numpy(np.ascontiguousarray(samples))[None,:],normalize=False).reshape(-1)
                if vector.numel()!=192 or not torch.isfinite(vector).all():raise ValueError('Invalid voice embedding')
                vectors[label]=vector
                times[label]=time.perf_counter()-begin
                hashes[label]=hashlib.sha256(np.asarray(samples,dtype='<f4').tobytes()).hexdigest()
            for method in ('small','large'):
                for guide in ('author_raw','past'):
                    scores=[float(torch.nn.functional.cosine_similarity(vectors[guide],vectors[f'{method}_{i}'],dim=0)) for i in (0,1)] if guide in vectors else []
                    predicted.append(dict(example=r['example'],key=r['key'],scope=r['scope'],split=r['split'],parent=r['parent'],
                        method=method,guide=guide,selected=f'{method}_{int(np.argmax(scores))}' if scores else 'author_raw',
                        cosine=scores,embedding_seconds=times,pcm_sha256=hashes,enrollment=past))
    write_jsonl(OUT/'predictions.jsonl',predicted)
    done.write_text(json.dumps(dict(protocol_sha256=digest(lock),predictions_sha256=digest(OUT/'predictions.jsonl'),
        decisions=len(predicted),model_startup_seconds=startup,total_wall_seconds=time.perf_counter()-start),indent=2)+'\n')
    print(len(predicted),'decisions',flush=True)


if __name__=='__main__':main()
