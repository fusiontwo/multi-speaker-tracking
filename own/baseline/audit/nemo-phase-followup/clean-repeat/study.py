"""Freeze inputs and identify the historical 0.32 s comparison runs."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import wave

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
ROOT = (BASE/'.artifacts').resolve()
STACKS = {'A':'cu13','B':'cu12'}
def now():
    return datetime.now(timezone.utc).isoformat()
def load(path):
    return json.loads(path.read_bytes())
def dump(path,data):
    tmp=path.with_suffix(path.suffix+'.pending')
    tmp.write_text(json.dumps(data,indent=2)+'\n')
    tmp.replace(path)
def sha(path):
    with path.open('rb') as f:
        h=hashlib.sha256()
        for buf in iter(lambda:f.read(1024*1024),b''):
            h.update(buf)
    return h.hexdigest()
def original(side):
    return ROOT/'outputs'/f'nemo-official-{STACKS[side]}-sdm-0.32'
def manifest(folder):
    return [json.loads(line) for line in (folder/'audio.jsonl').read_text().splitlines()]
def freeze(side):
    folder=original(side)
    argv=load(folder/'command.json')
    cfg=dict(arg.split('=',1) for arg in argv[2:])
    expected=dict(batch_size='32',collar='0',ignore_overlap='false',precision='bf16',compile_encoder='false',
                  max_batch_dur='3000.0',chunk_left_context='0',spkcache_len='264',chunk_len='3',
                  chunk_right_context='1',fifo_len='264',spkcache_update_period='222')
    assert {k:v for k,v in cfg.items() if k not in ('dataset_manifest','model_path','out_preds_tensors','out_rttm_dir')}==expected
    assert Path(cfg['dataset_manifest'])==folder/'audio.jsonl'
    assert Path(argv[0])==ROOT/'env'/('nemotron-official-'+STACKS[side])/'bin/python'
    assert 'seed_everything(42)' in Path(argv[1]).read_text()
    model=Path(cfg['model_path'])
    model_sha=sha(model)
    assert model_sha==load(BASE/'locks/hub.json')['nemotron']['files'][model.name]['sha256']
    provider={Path(r['member']).name:r for r in load(BASE/'evidence/inputs/ami-sdm-provider.json')['files']}
    rows=[]
    for r in manifest(folder):
        audio=Path(r['audio_filepath']); uid=audio.stem
        ref=Path(r['rttm_filepath'])
        src=provider[uid+'.Array1-01.wav']
        assert audio.samefile(ROOT/'data/ami/sdm'/Path(src['member']).name)
        assert ref.stem==uid and r['offset']==0
        file_sha=sha(audio)
        assert file_sha==src['sha256']
        with wave.open(str(audio)) as w:
            assert (w.getframerate(),w.getnchannels(),w.getsampwidth(),w.getnframes())==(16000,1,2,src['frames'])
            assert abs(r['duration']-w.getnframes()/16000)<1e-6
            pcm=hashlib.sha256()
            for buf in iter(lambda:w.readframes(524288),b''):
                pcm.update(buf)
        assert pcm.hexdigest()==src['verified_pcm_sha256']
        rows.append(dict(uid=uid,real_audio=str(audio.resolve()),wav_sha256=file_sha,pcm16_sha256=pcm.hexdigest(),
                         frames=src['frames'],ref=str(ref),ref_sha256=sha(ref),duration=r['duration']))
    assert len(set(r['uid'] for r in rows))==len(rows)==16
    site=next((Path(argv[0]).parents[1]/'lib').glob('python*/site-packages'))
    return dict(manifest=str(folder/'audio.jsonl'),manifest_sha256=sha(folder/'audio.jsonl'),rows=rows,settings=cfg,
                command_sha256=sha(folder/'command.json'),script_sha256=sha(Path(argv[1])),model_sha256=model_sha,
                torch_version_py_sha256=sha(site/'torch/version.py'),sortformer_sha256=sha(site/'nemo/collections/asr/models/sortformer_diar_models.py'))
def previous():
    outs=ROOT/'outputs'
    candidates=[]
    for parent in sorted(outs.iterdir()):
        if 'nemo' not in parent.name:continue
        for f in sorted(parent.rglob('command.json')):
            args=load(f)
            if not isinstance(args,list):continue
            opts=dict(v.split('=',1) for v in args[2:] if isinstance(v,str) and '=' in v)
            if opts.get('chunk_len')!='3' or 'sdm' not in str(f.parent):continue
            mp=Path(opts.get('dataset_manifest','/missing'))
            candidates.append(dict(run=str(f.parent.relative_to(outs)),interpreter=args[0],feature_budget=opts.get('max_batch_dur','default'),
                                   manifest_rows=len(mp.read_text().splitlines()) if mp.is_file() else None,command_sha256=sha(f)))
    logs={}
    for s in STACKS:
        log=ROOT/'logs'/(original(s).name+'.log')
        t=log.read_text()
        logs[s]=dict(path=str(log),sha256=sha(log),seed_42_messages=t.count('Seed set to 42'),
                     fresh_decode_messages=t.count('No saved prediction tensors found.'),profiles=t.count('Inference profile:'),
                     profile=next(x for x in t.splitlines() if x.startswith('Inference profile:')))
        assert logs[s]['seed_42_messages']==logs[s]['fresh_decode_messages']==logs[s]['profiles']==1
    return dict(candidate_commands=candidates,original_logs=logs,conclusion='One qualifying decode per official stack. Torch 2.8 clean repeats use different runtimes. Four-row subsets, lean/default-budget runs, managed skips, other latencies and TPDF seed 0/1/2 are separate controls.',
                dither=[str(p.parent) for p in sorted((outs/'nemotron-lowlat-dither-20261202').glob('*/record.json'))],
                old_28_frame_receipt=str(BASE/'evidence/inputs/nemo-sdm-0.32-repeat-frames.json'))
if __name__=='__main__':
    assert not (HERE/'registration.json').exists()
    inputs={s:freeze(s) for s in STACKS}
    assert inputs['A']['rows']==inputs['B']['rows']
    dump(HERE/'registration.json',dict(registered_utc=now(),prereg_sha256=sha(HERE/'preregister.md'),seed=42,order=['A','B'],inputs=inputs,history=previous()))
