"""Inspect existing B cache receipts for the eight frozen A tracks and same-session controls."""
import ast
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import struct
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ART = (ROOT/'.artifacts').resolve()
WORK = ART/'outputs/dicow-nsf-b-token-recovery'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cached_arrays(path):
    def array(blob):
        assert blob[:8] == b'\x93NUMPY\x01\x00'
        size = int.from_bytes(blob[8:10], 'little')
        head = ast.literal_eval(blob[10:10+size].decode().strip())
        n, width = head['shape']
        assert n in (1, 2) and 0 < width <= 100000 and not head['fortran_order']
        kind = {'<i8':'q', '<i4':'i'}[head['descr']]
        data = struct.unpack('<'+str(n*width)+kind, blob[10+size:])
        return [data[i*width:(i+1)*width] for i in range(n)]
    with zipfile.ZipFile(path) as archive:
        return [array(archive.read(name+'.npy')) for name in ('tokens','labels')]


def report():
    a = json.loads((HERE/'a.json').read_bytes())
    masks = json.loads((HERE.parent/'nsf-mask-equivalence.json').read_bytes())
    live = WORK/'tokens'
    config = next(Path(json.loads((live/'00000.json').read_bytes())['raw_run']).glob('outputs/*/*/.hydra/config.yaml'))
    lines = config.read_text().splitlines()
    mask = Path(lines[lines.index('  eval_diar_cutsets:')+1].removeprefix('  - '))
    assert sha(mask) == masks['archive_sha256'][1]
    A = {(r['session'], r['speaker']):r for r in a['rows']}
    target = {(r['session'],r['speaker']) for r in a['missing_tracks']}
    assert len(target)==8 and len(A)==777
    order = []
    with gzip.open(mask,'rt') as stream:
        for line in stream:
            c=json.loads(line)
            order.extend((c['recording']['id'], s, c['id']+','+s) for s in sorted({v['speaker'] for v in c['supervisions']}))
    assert len(order)==777 and {(sid,s) for sid,s,_ in order}==set(A)
    controls={}
    for sid,s,_ in order:
        if A[sid,s]['emitted_segments'] and any(x==sid for x,_ in target):
            controls.setdefault(sid,(sid,s))
    assert len(controls)==8
    added=json.loads((ART/'models/dicow/added_tokens.json').read_bytes())
    controls_only={added[k] for k in ('<|endoftext|>','<|startoftranscript|>','<|transcribe|>','<|en|>')}
    vocab={v:k for k,v in json.loads((ART/'models/dicow/vocab.json').read_bytes()).items()}
    # Recording and speaker labels contain ASCII and no whitespace, so byte-fallback decoding is unnecessary.
    origins={}
    for trace in WORK.glob('decode-*/batch-origins.jsonl'):
        for line in trace.read_bytes().split(b'\n')[:-1]:
            r=json.loads(line)
            if r['mode']=='raw':
                assert r['batch'] not in origins and r['source']==str(trace.parent)
                origins[r['batch']]=(r['source'],r['receipt_sha256'])
    assert sorted(origins)==list(range(len(origins))) and len(origins)<=389
    sessions=Counter(sid for sid,_,_ in order)
    buffered=Counter()
    owners=set()
    ownership=hashlib.sha256()
    targets=target|set(controls.values())
    rows=[]
    unavailable=[]
    checked=0
    for i,(sid,s,owner) in enumerate(order):
        batch,row=divmod(i,2)
        if batch>=len(origins):
            if (sid,s) in targets:
                unavailable.append(dict(session=sid,speaker=s,batch=batch,row=row,role='A-empty' if (sid,s) in target else 'control'))
            continue
        if row==0:
            path=live/f'{batch:05d}.npz'
            meta=path.with_suffix('.json')
            receipt=json.loads(meta.read_bytes())
            assert origins[batch]==(receipt['raw_run'],sha(meta))
            assert receipt['request']['index']==batch and sha(path)==receipt['sha256']
            tokens,labels=cached_arrays(path)
            assert len(labels)==len(tokens)==min(2,len(order)-i)
        label=''.join(vocab[n] for n in labels[row] if n not in controls_only|{-100})
        assert label==owner and (sid,s) not in owners
        owners.add((sid,s))
        ownership.update(json.dumps([i,label,sid,s],ensure_ascii=False).encode()+b'\n')
        checked+=1
        buffered[sid]+=1
        if (sid,s) in targets:
            distinct=list(dict.fromkeys(tokens[row]))
            rows.append(dict(session=sid,speaker=s,batch=batch,row=row,role='A-empty' if (sid,s) in target else 'control',
                             label=label,only_decoder_control_ids=set(distinct)<=controls_only,
                             lexical_id_count=sum(0<=x<added['<|endoftext|>'] for x in tokens[row]),
                             unique_token_ids=distinct if (sid,s) in target else None,
                             token_payload_sha256=receipt['sha256'],meta_sha256=origins[batch][1]))
    assert checked==len(owners)==min(len(order),len(origins)*2)
    return dict(completed_B_batches=len(origins),expected_B_batches=389,verified_unique_label_owners=checked,
                ordered_ownership_sha256=ownership.hexdigest(),expected_label_owners=len(order),
                recordings_all_raw_tracks=sum(buffered[k]==n for k,n in sessions.items()),
                recordings_partial_raw_tracks=sum(0<buffered[k]<n for k,n in sessions.items()),
                recordings_no_raw_tracks=sum(buffered[k]==0 for k in sessions),
                subset='frozen eight A-empty tracks and their first A-nonempty track in each shared recording',
                mask_sha256=sha(mask),a_receipt_sha256=sha(HERE/'a.json'),source_sha256=sha(Path(__file__)),
                vocab_sha256=sha(ART/'models/dicow/vocab.json'),added_tokens_sha256=sha(ART/'models/dicow/added_tokens.json'),
                decoder_control_ids=sorted(controls_only),rows=rows,unavailable=unavailable)


if __name__=='__main__':
    import os, tempfile
    work=report()
    with tempfile.NamedTemporaryFile('w',dir=HERE,delete=False) as f:
        json.dump(work,f,indent=1,allow_nan=False); f.write('\n'); f.flush();os.fsync(f.fileno())
    path=HERE/'prefix-tokens.json'
    os.replace(f.name,path)
    print([(k,len([r for r in work['rows'] if r['role']==k]),sum(r['only_decoder_control_ids'] for r in work['rows'] if r['role']==k)) for k in ('A-empty','control')],work['unavailable'])
