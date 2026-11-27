"""Trace fixed AMI prefixes through two upstream NeMo source trees with one locked checkpoint."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from omegaconf import OmegaConf

base = Path(__file__).resolve().parents[1]
assets = (base/'.artifacts').resolve()
inputs = base/'evidence/inputs'
publication = '079e48770098a4cffcf542a4bc974cafc84502a3'
first_card = '058046ecdbf9b6e5a1589b5e429328988520413f'
current = '9b3fd8024303b2605990f4d07b86a43c204e32bb'
ids = ('EN2002b', 'EN2002c', 'ES2004a', 'ES2004b')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def tensor(value):
    raw = value.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
    return dict(shape=list(value.shape), dtype=str(value.dtype), sha256=hashlib.sha256(raw).hexdigest())


def source_tree(revision):
    return assets/'src'/('nemotron' if revision == current else 'nemotron-publication-'+revision)


def verify_imports(receipt):
    revision = receipt['revision']
    source = source_tree(revision)
    listing = subprocess.check_output(['git','-C',source,'ls-tree','-rz',revision,'--','nemo'])
    blobs = {}
    for line in listing.split(b'\0'):
        if line:
            entry, path = line.split(b'\t',1)
            blobs[os.fsdecode(path)] = entry.split()[2].decode()
    for path,digest in receipt['imported_sources'].items():
        raw = (source/path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest, path
        header = f'blob {len(raw)}\0'.encode()
        assert hashlib.sha1(header+raw).hexdigest() == blobs[path], path
    return len(receipt['imported_sources'])


def record(revision, device):
    source = source_tree(revision)
    directory = assets/'outputs'/f'nemo-source-control-{device}-{revision[:12]}'
    assert subprocess.check_output(['git','-C',source,'rev-parse','HEAD'],text=True).strip() == revision
    sys.path.insert(0, str(source))
    sys.path.insert(0, str(source/'examples/speaker_tasks/diarization/neural_diarizer'))
    entry = importlib.import_module('e2e_diarize_speech')
    import nemo
    assert Path(nemo.__file__).resolve() == source/'nemo/__init__.py'
    assert torch.cuda.is_available() == (device == 'cuda')
    checkpoint = assets/'models/nemotron/Nemotron-3-Diarization.nemo'
    release, = (r for r in json.loads((base/'evidence/releases.json').read_bytes())
                if r['model']=='nemotron' and r['file']==checkpoint.name)
    assert sha(checkpoint) == release['sha256']
    full = assets/'outputs/nemo-sdm-0.32/audio.jsonl'
    roster = {Path(r['audio_filepath']).stem:r for r in map(json.loads,full.read_bytes().splitlines())}
    originals = {Path(r['member']).name:r['sha256'] for r in json.loads((inputs/'ami-sdm-provider.json').read_bytes())['files']}
    directory.mkdir(exist_ok=False)
    manifest = directory/'audio.jsonl'
    records = []
    with manifest.open('w') as stream:
        for uid in ids:
            row = roster[uid].copy()
            wave = Path(row['audio_filepath']).resolve()
            assert sha(wave)==originals[wave.name] and row['duration']>64 and row['offset']==0
            row['duration']=64
            stream.write(json.dumps(row)+'\n')
            records.append(dict(uid=uid, source_wave_sha256=originals[wave.name],
                                reference_sha256=sha(Path(row['rttm_filepath'])), seconds=row['duration']))

    stages = {}
    cache_steps = []
    load_model = entry.load_diarization_model

    def observer(name):
        def hook(module, arguments, output):
            tensors = output if isinstance(output,(list,tuple)) else [output]
            stages[name].append([tensor(x) for x in tensors if isinstance(x,torch.Tensor)])
        return hook

    def instrument(*args, **kwargs):
        model = load_model(*args, **kwargs)
        layers = {'mel':model.preprocessor, 'subsampling':model.encoder.pre_encode,
                  'first_encoder_layer':model.encoder.layers[0], 'last_encoder_layer':model.encoder.layers[-1],
                  'encoder':model.encoder}
        if model.transformer_encoder is not None:
            layers['transformer'] = model.transformer_encoder
        for name,module in layers.items():
            stages[name] = []
            module.register_forward_hook(observer(name))
        if revision==current and device=='cuda':
            original_step=model.forward_streaming_step

            def cache_shape(state):
                return dict(fifo_frames=state.fifo.shape[1],cache_frames=state.spkcache.shape[1],
                            compressed=bool(state.spkcache_compressed),has_speaker_permutation=state.spk_perm is not None)

            def observe_step(*args, **kwargs):
                before=cache_shape(kwargs['streaming_state'])
                start=kwargs['total_preds'].shape[1]
                result=original_step(*args, **kwargs)
                state, accumulated=result[:2]
                cache_steps.append(dict(start=start,end=accumulated.shape[1],before=before,after=cache_shape(state)))
                return result

            model.forward_streaming_step=observe_step
        return model

    entry.load_diarization_model = instrument
    cfg = OmegaConf.structured(entry.DiarizationConfig)
    for k,v in dict(model_path=str(checkpoint), dataset_manifest=str(manifest), batch_size=32,
                    collar=0., ignore_overlap=False, precision='bf16' if device=='cuda' else '32',
                    max_batch_dur=3000., chunk_left_context=0, spkcache_len=264, chunk_len=3,
                    chunk_right_context=1, fifo_len=264, spkcache_update_period=222,
                    out_rttm_dir=str(directory/'rttm'),out_preds_tensors=str(directory/'predictions.pt')).items():
        cfg[k] = v
    (directory/'config.json').write_text(json.dumps(OmegaConf.to_container(cfg),indent=2)+'\n')
    previous = Path.cwd()
    try:
        os.chdir(directory)
        entry.main.__wrapped__(cfg)
    finally:
        os.chdir(previous)
    predictions = torch.load(directory/'predictions.pt', map_location='cpu', weights_only=True)
    posteriors = {uid:tensor(value) for uid,value in zip(predictions['metadata']['recording_ids'],predictions['predictions'],strict=True)}
    assert posteriors.keys()==set(ids) and all(stages.values())
    dependencies = {}
    for module in list(sys.modules.values()):
        file = getattr(module,'__file__',None)
        if not isinstance(file,str):
            continue
        path = Path(file).resolve()
        if path.is_relative_to(source/'nemo') and path.suffix=='.py':
            dependencies[str(path.relative_to(source))]=sha(path)
    result = dict(revision=revision, device=device, checkpoint=release, records=records,
                  stages=stages, posteriors=posteriors, rttm={k:sha(directory/'rttm'/(k+'.rttm')) for k in ids},
                  config_sha256=sha(directory/'config.json'), imported_sources=dependencies)
    if cache_steps:
        assert cache_steps[0]['start']==0 and all(a['end']==b['start'] for a,b in zip(cache_steps,cache_steps[1:]))
        assert cache_steps[-1]['end']>=max(value.shape[1] for value in predictions['predictions'])
        result['streaming_cache_steps']=cache_steps
    (directory/'completed.json').write_text(json.dumps(result,indent=2)+'\n')
    print(revision,device,{k:len(v) for k,v in stages.items()},flush=True)


def compare(device, earlier):
    folders=[assets/'outputs'/f'nemo-source-control-{device}-{v[:12]}' for v in (earlier,current)]
    proofs=[f/'completed.json' for f in folders]
    a,b=[json.loads(p.read_bytes()) for p in proofs]
    assert a['checkpoint']==b['checkpoint'] and a['records']==b['records'] and a['stages'].keys()==b['stages'].keys()
    ca,cb=[json.loads((f/'config.json').read_bytes()) for f in folders]
    assert {k for k in ca if ca[k]!=cb[k]}=={'dataset_manifest','out_rttm_dir','out_preds_tensors'}
    assert (folders[0]/'audio.jsonl').read_bytes()==(folders[1]/'audio.jsonl').read_bytes()
    stages={}
    for k,values in a['stages'].items():
        after=b['stages'][k]
        assert len(values)==len(after)
        different=[i for i,(x,y) in enumerate(zip(values,after)) if x!=y]
        stages[k]=dict(calls=len(values),different_calls=different)
    before,after=[torch.load(f/'predictions.pt',map_location='cpu',weights_only=True) for f in folders]
    assert before['metadata']['recording_ids']==after['metadata']['recording_ids']
    results={}
    for uid,x,y in zip(before['metadata']['recording_ids'],before['predictions'],after['predictions'],strict=True):
        assert x.shape==y.shape
        d=(x.float()-y.float()).abs()
        results[uid]=dict(elements=x.numel(), different_elements=int(torch.count_nonzero(d)),
                          max_abs=float(d.max()), different_strict_half_decisions=int(((x>0.5)!=(y>0.5)).sum()),
                          equal_rttm=a['rttm'][uid]==b['rttm'][uid])
    deps=sorted(set(a['imported_sources'])|set(b['imported_sources']))
    entry_path='examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py'
    entries={}
    for rev in (earlier,current):
        tree=source_tree(rev)
        entry=tree/entry_path
        blob=subprocess.check_output(['git','-C',tree,'rev-parse',f'{rev}:{entry_path}'],text=True).strip()
        assert blob==subprocess.check_output(['git','-C',tree,'hash-object',entry],text=True).strip()
        entries[rev]=dict(path=entry_path,blob=blob,sha256=sha(entry))
    report=dict(revisions=[earlier,current],device=device,precision=ca['precision'],records=a['records'],
                checkpoint_sha256=a['checkpoint']['sha256'],roster_sha256=sha(folders[0]/'audio.jsonl'),
                official_entry_points=entries,
                git_verified_imported_modules={q['revision']:verify_imports(q) for q in (a,b)},
                receipts={str(f):sha(f) for f in proofs},stages=stages,results=results,
                changed_imported_sources={k:[q['imported_sources'].get(k) for q in (a,b)] for k in deps
                                         if a['imported_sources'].get(k)!=b['imported_sources'].get(k)},
                scope='Fixed AMI SDM four-prefix source-version control. A public repository date does not identify the original run environment.')
    label = 'paper' if earlier==publication else 'release'
    (inputs/f'nemo-{label}-source-control-{device}.json').write_text(json.dumps(report,indent=2)+'\n')
    print(stages,results,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('role',choices=('publication','current','compare'))
    p.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    p.add_argument('--first-score-card',action='store_true',help='Use the repository snapshot at the first release card with scores.')
    args=p.parse_args()
    earlier=first_card if args.first_score_card else publication
    if args.role=='compare':
        compare(args.device,earlier)
    else:
        record(earlier if args.role=='publication' else current, args.device)
