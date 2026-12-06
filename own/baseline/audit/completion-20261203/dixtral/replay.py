import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=(ROOT/'.artifacts').resolve()
ORIG=ART/'outputs/dixtral-asr-torch210-nsf-primary/group-00060/attempt-001'
NSF=ORIG
AMI=ART/'outputs/dixtral-asr-torch210-ami-sdm-primary/group-00002/attempt-001'
RECIPE=ROOT/'recipes/dixtral_asr.sh'
AUDIT=ROOT/'audit/dixtral-meeting-followup/insertion-attribution'
sys.path[:0]=[str(HERE),str(AUDIT)]
from batch_cache import digest as hash_record, write as atomic_write
def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def write(p,d):
    atomic_write(p,d)
def items():
    with gzip.open(ORIG/'reference.jsonl.gz','rt') as f:
        return list(map(json.loads,f))
def by_speaker(path):
    rows=read(path)
    assert len(rows) in (3,4) and len({r['speaker'] for r in rows})==len(rows)
    return {r['speaker']:r['words'] for r in rows}
def prepare():
    from corpus import longest_loop
    runtime=read(ORIG/'runtime.json')
    assert digest(ORIG/'reference.jsonl.gz')==runtime['inputs'] and runtime['device']=='cuda' and not runtime['source_modified']
    assert runtime['packages']['torch']=='2.10.0+cu128'
    assert digest(RECIPE)=='828a101df3a82fc64ede2d1c6108bdfd602acf908a96702569a1b2465877d142'
    receipt=read(ORIG/'completed.json')
    roster={}
    for cut in items():
        cid=cut['id']
        sid=cut['recording']['id']
        root=ORIG/'decode/test_reference/0/wer'/sid
        roster[cid]=sorted({r['speaker'] for r in cut['supervisions']})
        assert set(roster[cid])==set(by_speaker(root/'tcp_wer_hyp.json'))
        assert {digest(root/x) for x in ['ref.json','tcp_wer_hyp.json']}==set(receipt['transcript_sha256'][sid])
    if ORIG==NSF:
        archive=by_speaker(root.parent/'sdm_MTG_32069_sc_plaza_0/tcp_wer_hyp.json')['Beth']
        assert longest_loop(archive.split())['full_cycles']==359
    else:
        candidates=[]
        for file in ORIG.parents[1].glob('group-*/attempt-*/completed.json'):
            v=read(file)
            if v['recordings']==1:
                candidates.append((-v['counts']['cp_insertions'],str(file.parent)))
        assert min(candidates)==(-59,str(ORIG)) and sum(map(len,roster.values()))==4
    assert longest_loop('test word'.split()*10)['full_cycles']==10 and longest_loop(['test','word']) is None
    return dict(runtime=runtime,roster=roster,archive=receipt,observer_sha256=digest(HERE/'observer.py'),receipt_sha256=digest(ORIG/'completed.json'))
def batch_roster():
    cfg = (ORIG/'hydra/.hydra/config.yaml').read_text()
    width, = re.findall(r'^  per_device_eval_batch_size: (\d+)$',cfg,re.MULTILINE)
    trace = (ORIG/'decode.log').read_text()
    live_width, = re.findall(r'^  Batch size = (\d+)$',trace,re.MULTILINE)
    n, = re.findall(r'^  Num examples = (\d+)$',trace,re.MULTILINE)
    assert width == live_width and 'group_by_length=False' in trace
    width = int(width)
    cuts = items()
    rt = read(ORIG/'runtime.json')
    assert digest(ORIG/'reference.jsonl.gz') == rt['inputs']
    # Native LhotseLongFormDataset indexes each cut in order, then the sorted speakers within it.
    keys = [(cut['id'],name) for cut in cuts for name in sorted({s['speaker'] for s in cut['supervisions']})]
    assert width == 2 and len(keys) == len(set(keys)) == int(n)
    return [keys[i:i+width] for i in range(0,len(keys),width)]


def read_streams(path,batches,generated):
    keys = [k for batch in batches for k in batch]
    rows = list(map(json.loads,path.read_bytes().splitlines()))
    by_id = {(r['cut'],r['speaker']):r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != set(keys):
        raise ValueError(f'Missing, repeated or foreign speaker stream in {path.name}')
    if generated:
        if list(by_id) != keys:
            raise ValueError('Generated streams differ from the original cut and speaker order')
        for batch in batches:
            for k in batch:
                if [tuple(item) for item in by_id[k]['batch']] != batch:
                    raise ValueError('Generation companions differ from the original evaluation minibatch')
    return by_id


def verify_origins(out,batches,raw,observed,cache):
    if observed['native_batches']!=[[list(k) for k in batch] for batch in batches]:
        raise ValueError('Observation manifest differs from the archived batch roster')
    if len(observed['origins'])!=len(batches) or len(observed['calls'])!=len(batches):
        raise ValueError('Observation manifest omitted or duplicated a native call')
    for i,(batch,origin,call) in enumerate(zip(batches,observed['origins'],observed['calls'],strict=True)):
        envelope=read(cache/f'batch-{i:03d}.json')
        record=envelope['record']
        assert origin['index']==i and origin['origin'] in ('native','verified-cache','native-stateful-verification')
        assert hash_record(record)==origin['receipt_sha256']==envelope['sha256']
        req=record['request']
        assert req['index']==i and req['binding']==observed['cache_binding'] and req['owners']==[list(k) for k in batch]
        assert record['token_ids']==[raw[k]['returned'] for k in batch]
        input_hashes={name:{'shape':t['shape'],'dtype':t['dtype'],'sha256':t['bytes_sha256']} for name,t in call.items()}
        assert all(raw[k]['inputs']==input_hashes for k in batch)
        for t in call.values():
            assert Path(t['path']).name==t['path'] and digest(out/t['path'])==t['file_sha256']
    assert set(observed['audio'])=={cut for batch in batches for cut,_ in batch}
    for audio in observed['audio'].values():
        assert Path(audio['path']).name==audio['path'] and digest(out/audio['path'])==audio['file_sha256']


def summarize(out,info):
    from corpus import longest_loop
    batches = batch_roster()
    raw = read_streams(out/'generated.jsonl',batches,True)
    native = read_streams(out/'scorer-inputs.jsonl',batches,False)
    observed=read(out/'observed-inputs.json')
    if 'origins' in observed:
        cache=HERE/('batch-cache-nsf' if ORIG==NSF else 'batch-cache-ami')
        verify_origins(out,batches,raw,observed,cache)
    expected={(c,s) for c,sp in info['roster'].items() for s in sp}
    assert set(raw)==expected==set(native) and len(expected)==(6 if ORIG==NSF else 4)
    runtime=read(out/'runtime.json')
    for key in ('python','checkpoint','code','packages','inputs','device','source_modified','wave_or_mask_transform_sha256'):
        assert info['runtime'][key]==runtime[key],key
    rows=[]
    for cut in items():
        cid=cut['id']
        sid=cut['recording']['id']
        old=ORIG/'decode/test_reference/0/wer'/sid
        new=next((out/'decode').glob('*/0/wer/'+sid))
        assert digest(old/'ref.json')==digest(new/'ref.json')
        before,after=(by_speaker(p/'tcp_wer_hyp.json') for p in (old,new))
        for s in before:
            r=raw[cid,s]
            q=native[cid,s]
            assert r['returned'][:len(r['prompt'])]==r['prompt']
            assert len(q['segments'])==1
            trimmed=r['returned'][len(r['prompt']):]
            assert trimmed[:len(r['continuation'])]==r['continuation']
            texts=dict(raw_continuation=r['raw'],release_pre_normalization=q['segments'][0]['text'],
                       final_normalized=after[s],archived_normalized=before[s])
            # Preserve raw and normalized forms; the known cycle is entirely ASCII words.
            loops={key:longest_loop(re.findall(r"[a-z]+",v.lower())) for key,v in texts.items()}
            rows.append(dict(cut=cid,speaker=s,same_normalized=after[s]==before[s],loop=loops,
                             finite_prompt=len(r['prompt']),generated_tokens=len(r['continuation'])))
    table=next((out/'decode').glob('*/0/all_session_wer.csv'))
    with table.open() as f: counts=list(csv.DictReader(f))
    totals={k:sum(int(v[k]) for v in counts) for k in info['archive']['counts']}
    result=dict(native_batches=batches,speakers=rows,all_normalized_identical=all(r['same_normalized'] for r in rows),cp_counts=totals,
                same_cp_counts=totals==info['archive']['counts'],runtime=digest(out/'runtime.json'),input=info['runtime']['inputs'])
    write(out/'verified.json',result)
    write(target_file('result'),dict(path=str(out),inputs_receipt=digest(out/'observed-inputs.json'),**result))

def target_file(name):
    return HERE/((name if ORIG==NSF else 'ami-'+name)+'.json')

def main():
    global ORIG
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['check','run'])
    p.add_argument('--ami',action='store_true')
    args=p.parse_args()
    ORIG=AMI if args.ami else NSF
    info=prepare()
    if args.action=='check':
        write(target_file('preflight'),info)
        return
    assert info==read(target_file('preflight'))
    if target_file('result').is_file():
        done=read(target_file('result'))
        out=Path(done['path'])
        if digest(out/'observed-inputs.json')!=done['inputs_receipt']:
            raise ValueError('The published Dixtral observer receipt changed')
        summarize(out,info)
        return
    with (ART/'large-gpu.lock').open('r') as main_lock,(ART/'dicow-second-gpu.lock').open('r') as side_lock:
        for lock in (main_lock,side_lock):
            fcntl.flock(lock,fcntl.LOCK_EX)
        assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader']).strip()
        assert int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits']))>=14336
        assert shutil.disk_usage(ART).free>43_000_000_000
        assert int(next(s for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')).split()[1])>16*1024**2
        out=Path(tempfile.mkdtemp(prefix='run-',dir=HERE))
        old='"$base/recipes/dixtral_trace_asr_tokens.py"'
        text=RECIPE.read_text()
        assert text.count(old)==1
        text=text.replace(old,'"$base/audit/completion-20261203/dixtral/rich_observer.py"')
        roster=batch_roster()
        public=read(HERE/'public-copy.json')
        assert public['revision']==info['runtime']['checkpoint'] and len(public['weights'])==2
        binding=dict(preflight=digest(target_file('preflight')),recipe=digest(RECIPE),runtime=info['runtime'],
                     weights=public['weights'],observer=digest(HERE/'rich_observer.py'),cache=digest(HERE/'batch_cache.py'),
                     cohort='nsf' if ORIG==NSF else 'ami',roster=roster)
        env={**os.environ,'DIXTRAL_REPLAY_BINDING':json.dumps(binding),'DIXTRAL_PYTHON':info['runtime']['python'],'DIXTRAL_TRACE_ASR_TOKENS':'1','DIXTRAL_EXPECTED_STREAMS':str(sum(map(len,info['roster'].values()))),'HF_HUB_OFFLINE':'1',
             'TRANSFORMERS_OFFLINE':'1','PYTHONDONTWRITEBYTECODE':'1'}
        with (out/'decode.log').open('w') as log:
            subprocess.run(['timeout','--kill-after=10','900','bash','-c',text,str(RECIPE),'--loaded-benchmark-script',
                            str(ORIG/'reference.jsonl.gz'),str(out),'asr'],cwd=ROOT,env=env,stdout=log,stderr=log,check=True)
        summarize(out,info)
if __name__=='__main__':
    main()
