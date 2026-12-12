"""Compare stored B timestamp symbols against sealed A boundaries without running a decoder or scorer."""
import ast
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import prefix_tokens as cached


def read(p):
    return json.loads(p.read_bytes())


def source_function(path,name):
    node,=[n for n in ast.walk(ast.parse(path.read_text())) if isinstance(n,ast.FunctionDef) and n.name==name]
    ns={'re':re}
    exec(compile(ast.Module([node],[]),str(path),'exec'),ns)
    return ns[name]


def main():
    art=cached.ART
    work=cached.WORK
    receipt=read(HERE/'prefix-tokens.json')
    count=receipt['completed_B_batches']
    archive=read(HERE.parent/'recovery/verified/nsf-diar-a.json')
    masks=read(HERE.parent/'nsf-mask-equivalence.json')
    raw_meta=read(work/'tokens/00000.json')
    config,=Path(raw_meta['raw_run']).glob('outputs/*/*/.hydra/config.yaml')
    lines=config.read_text().splitlines()
    mask=Path(lines[lines.index('  eval_diar_cutsets:')+1].removeprefix('  - '))
    assert cached.sha(mask)==masks['archive_sha256'][1]==receipt['mask_sha256']
    ts_file,=(art/'env/dicow-official-torch270-b/lib').glob('python*/site-packages/transformers/models/whisper/tokenization_whisper_fast.py')
    upstream=art/'src/ts-asr-pristine-4f100c039dd1-b/src/utils/evaluation.py'
    offsets=source_function(ts_file,'_decode_with_timestamps')
    parse=source_function(upstream,'parse_string_to_objects')
    model=art/'models/dicow'
    vocab=read(model/'vocab.json')
    assert cached.sha(model/'vocab.json')==receipt['vocab_sha256']
    added=read(model/'added_tokens.json')
    assert cached.sha(model/'added_tokens.json')==receipt['added_tokens_sha256']
    start=added['<|0.00|>']
    eos=added['<|endoftext|>']
    assert added['<|notimestamps|>']==start-1
    # GPT-2 byte alphabet as used by Whisper: identify genuine Unicode whitespace even across pieces.
    native=list(range(ord('!'),ord('~')+1))+list(range(161,173))+list(range(174,256))
    left=[i for i in range(256) if i not in native]
    lookup={chr(x):x for x in native}
    lookup.update({chr(256+i):x for i,x in enumerate(left)})
    pieces={i:bytes(lookup[ch] for ch in token) for token,i in vocab.items() if i<eos}
    lexical=next(i for i,piece in pieces.items() if piece==b'h')
    class Presence:
        all_special_ids=[start-1]
        def decode(self,ids,skip_special_tokens):
            assert skip_special_tokens
            data=b''.join(pieces[i] for i in ids if 0<=i<eos)
            return 'x' if data.decode('utf-8','replace').strip() else ''
    reader=Presence()
    def bounds(tokens,cut_start,duration):
        tokens=[i if i!=-100 else eos for i in tokens]
        if tokens and tokens[0]==added['<|startofprev|>']:
            sot=added['<|startoftranscript|>']
            tokens=tokens[tokens.index(sot):] if sot in tokens else []
        return [(obj['start']+cut_start,obj['end']+cut_start)
                for obj in parse(offsets(reader,tokens,skip_special_tokens=True))
                if obj['end']<=duration+5]
    assert bounds([eos],0,60)==[]
    assert bounds([start,lexical,start+25],0,60)==[(0,.5)]
    assert bounds([start,lexical,start+26],0,60)!=[(0,.5)]
    assert bounds([start,lexical,start+1500,start,lexical,start+25],0,60)==[(0,30),(30,30.5)]
    origins={}
    for trace in work.glob('decode-*/batch-origins.jsonl'):
        for line in trace.read_bytes().split(b'\n')[:-1]:
            r=json.loads(line)
            if r['mode']=='raw' and r['batch']<count:
                assert r['batch'] not in origins and r['source']==str(trace.parent)
                origins[r['batch']]=(r['source'],r['receipt_sha256'])
    assert sorted(origins)==list(range(count))
    stream=0
    stats=Counter()
    exceptions=[]
    meetings={}
    owner_hash=hashlib.sha256()
    with gzip.open(mask,'rt') as data:
        for line in data:
            cut=json.loads(line)
            sid=cut['recording']['id']
            speakers=sorted({s['speaker'] for s in cut['supervisions']})
            if stream>=count*2:
                break
            table=Path(archive['table']).parent/'wer'/sid/'tcp_wer_hyp.json'
            assert cached.sha(table)==archive['per_session'][sid]['hyp_sha256']
            previous=read(table)
            assert all(r['session_id']==sid and r['speaker'] in speakers for r in previous)
            meeting=Counter()
            for who in speakers:
                bi,row=divmod(stream,2)
                if bi>=count:
                    break
                if row==0:
                    npz=work/'tokens'/f'{bi:05d}.npz'
                    meta=npz.with_suffix('.json')
                    m=read(meta)
                    assert m['request']['index']==bi and cached.sha(npz)==m['sha256']
                    assert origins[bi]==(m['raw_run'],cached.sha(meta))
                    tokens,labels=cached.cached_arrays(npz)
                owner=b''.join(pieces[i] for i in labels[row] if 0<=i<eos).decode()
                assert owner==cut['id']+','+who
                owner_hash.update(json.dumps([stream,owner,sid,who],ensure_ascii=False).encode()+b'\n')
                a=[(r['start_time'],r['end_time']) for r in previous if r['speaker']==who]
                b=bounds(tokens[row],cut['start'],cut['duration'])
                same=a==b
                if not same:
                    exceptions.append(dict(session=sid,speaker=who,batch=bi,row=row,A_segments=len(a),B_segments=len(b),
                                           first_difference=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),min(len(a),len(b)))))
                meeting.update(tracks=1,equal_tracks=same,empty_both=not a and not b,
                               A_segments=len(a),B_segments=len(b))
                stream+=1
            stats.update(meeting)
            meetings[sid]=dict(**meeting,complete=meeting['tracks']==len(speakers),total_tracks=len(speakers))
    assert owner_hash.hexdigest()==receipt['ordered_ownership_sha256'] and stream==receipt['verified_unique_label_owners']
    out=dict(batches=count,totals=stats,all_tracks_and_boundaries_equal_recordings=sum(m['complete'] and m['equal_tracks']==m['total_tracks'] for m in meetings.values()),
             completed_recordings=sum(m['complete'] for m in meetings.values()),exceptions=exceptions,meetings=meetings,
             binding={str(p):cached.sha(p) for p in (ts_file,upstream,HERE/'prefix-tokens.json',HERE/'prefix-timing-registration.md',Path(__file__))},
             scope='Timestamp boundaries on stored track prefixes. No words, official B transcripts or WER have been produced by this inspection.')
    p=HERE/'prefix-timing.json'
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(out,indent=1)+'\n')
    os.replace(tmp,p)
    print(count,dict(stats),out['all_tracks_and_boundaries_equal_recordings'],out['completed_recordings'])


if __name__=='__main__':
    main()
