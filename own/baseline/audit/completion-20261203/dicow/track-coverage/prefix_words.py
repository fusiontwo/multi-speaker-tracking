"""Inspect lexical equality of signed B token receipts with already stored A hypotheses."""
from collections import Counter
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import runpy
import sys
import types

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from prefix_timing import cached, read, source_function


def row_hash(rows):
    standard=[(float(start).hex(),float(end).hex(),words) for start,end,words in rows]
    return hashlib.sha256(json.dumps(standard,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def main():
    from tokenizers import Tokenizer
    art=cached.ART
    model=art/'models/dicow'
    tokenizer=Tokenizer.from_file(str(model/'tokenizer.json'))
    site,=(art/'env/dicow-official-torch270-b/lib').glob('python*/site-packages/transformers')
    native=art/'src/ts-asr-pristine-4f100c039dd1-b/src'
    fast=site/'models/whisper/tokenization_whisper_fast.py'
    base=site/'tokenization_utils_base.py'
    norm=native/'txt_norm'
    # Import just the two local normalization files, bypassing the heavy package __init__.
    pkg=types.ModuleType('bound_nsf_text')
    pkg.__path__=[str(norm)]
    sys.modules[pkg.__name__]=pkg
    normalize=importlib.import_module(pkg.__name__+'.english').EnglishTextNormalizer()
    challenge_receipt=HERE.parent/'reference-normalization.json'
    challenge=None
    if challenge_receipt.exists():
        source=read(challenge_receipt)
        challenge_root=art/'src/chime-utils/chime_utils/text_norm/whisper_like'
        for root,key in [(norm,'native_files'),(challenge_root,'challenge_files')]:
            for name,value in source[key].items():
                assert cached.sha(root/name)==value
        pkg=types.ModuleType('chime_nsf_comparison')
        pkg.__path__=[str(challenge_root)]
        sys.modules[pkg.__name__]=pkg
        challenge=importlib.import_module(pkg.__name__+'.english').EnglishTextNormalizer()
        assert normalize('I’m ready')!=challenge('I’m ready')
    trim=runpy.run_path(str(native/'data/postprocess.py'))['truncate_at_repeating_ngram']
    parse=source_function(native/'utils/evaluation.py','parse_string_to_objects')
    clean=source_function(base,'clean_up_tokenization')
    offsets=source_function(fast,'_decode_with_timestamps')
    strip=source_function(fast,'_strip_prompt')
    added=read(model/'added_tokens.json')
    ts=added['<|0.00|>']
    eos=added['<|endoftext|>']
    assert ts-1==added['<|notimestamps|>'] and read(model/'tokenizer_config.json')['clean_up_tokenization_spaces']
    class Reader:
        all_special_ids=[ts-1]
        def decode(self,ids,skip_special_tokens):
            return clean(tokenizer.decode(ids,skip_special_tokens=skip_special_tokens))
    reader=Reader()
    def segments(ids,start,duration,comparison=None):
        ids=[eos if i==-100 else i for i in ids]
        ids=strip(reader,ids,added['<|startofprev|>'],added['<|startoftranscript|>'])
        rows=[]
        for r in parse(offsets(reader,ids,skip_special_tokens=True)):
            if r['end']>duration+5:
                continue
            raw=trim(r['text'])
            value=normalize(raw)
            if comparison is not None:
                other=challenge(raw)
                comparison['segments']+=1
                comparison['challenge_words']+=len(other.split())
                if other!=value:
                    comparison['changes'].append(dict(row=len(rows),time=r['start']+start,
                        native_sha256=hashlib.sha256(value.encode()).hexdigest(),
                        challenge_sha256=hashlib.sha256(other.encode()).hexdigest()))
            rows.append((r['start']+start,r['end']+start,value))
        return rows
    words=tokenizer.encode('Hello, world!',add_special_tokens=False).ids
    assert segments([ts,*words,ts+25],0,10)==[(0,.5,'hello world')]
    assert segments([ts,*words,ts+25],0,10)!=[(0,.5,'hello there')]
    assert segments([eos],0,10)==[]
    timing=read(HERE/'prefix-timing.json')
    prefix=read(HERE/'prefix-tokens.json')
    count=timing['batches']
    assert count==prefix['completed_B_batches']
    archive_file=HERE.parent/'recovery/verified/nsf-diar-a.json'
    archive=read(archive_file)
    assert cached.sha(Path(archive['receipt']))==archive['receipt_sha256']
    work=cached.WORK
    first=read(work/'tokens/00000.json')
    cfg,=Path(first['raw_run']).glob('outputs/*/*/.hydra/config.yaml')
    lines=cfg.read_text().splitlines()
    assert '  eval_text_norm: whisper_nsf' in lines
    mask=Path(lines[lines.index('  eval_diar_cutsets:')+1].removeprefix('  - '))
    assert cached.sha(mask)==prefix['mask_sha256']
    attest={}
    for trace in work.glob('decode-*/batch-origins.jsonl'):
        for line in trace.read_bytes().split(b'\n')[:-1]:
            r=json.loads(line)
            if r['mode']=='raw' and r['batch']<count:
                assert r['batch'] not in attest and r['source']==str(trace.parent)
                attest[r['batch']]=(r['source'],r['receipt_sha256'])
    assert sorted(attest)==list(range(count))
    totals=Counter()
    archive_counts=Counter()
    meetings={}
    compared={}
    owner_hash=hashlib.sha256()
    stream=0
    with gzip.open(mask,'rt') as data:
        for line in data:
            if stream>=count*2:
                break
            cut=json.loads(line)
            sid=cut['recording']['id']
            speakers=sorted({s['speaker'] for s in cut['supervisions']})
            binding=archive['per_session'][sid]
            folder=Path(archive['table']).parent/'wer'/sid
            assert binding['cut_id']==cut['id'] and cached.sha(folder/'tcp_wer_hyp.json')==binding['hyp_sha256']
            assert cached.sha(folder/'ref.json')==binding['ref_sha256']
            original=read(folder/'tcp_wer_hyp.json')
            assert all(r['session_id']==sid and r['speaker'] in speakers for r in original)
            track_hashes={}
            for speaker in speakers:
                bi,row=divmod(stream,2)
                if bi>=count:
                    break
                if row==0:
                    path=work/'tokens'/f'{bi:05d}.npz'
                    meta=path.with_suffix('.json')
                    record=read(meta)
                    assert record['request']['index']==bi and assert_binding(record,path,meta,attest[bi])
                    tokens,labels=cached.cached_arrays(path)
                key=reader.decode([i for i in labels[row] if i!=-100],True)
                assert key==cut['id']+','+speaker
                owner_hash.update(json.dumps([stream,key,sid,speaker],ensure_ascii=False).encode()+b'\n')
                start=cut['start']
                a=[(r['start_time'],r['end_time'],r['words']) for r in original if r['speaker']==speaker]
                comparison=dict(segments=0,challenge_words=0,changes=[]) if challenge else None
                b=segments(tokens[row],start,cut['duration'],comparison)
                if comparison is not None:
                    compared.setdefault(sid,{})[speaker]=comparison
                ha,hb=row_hash(a),row_hash(b)
                equal=a==b
                assert equal==(ha==hb)
                track_hashes[speaker]=[ha,hb]
                totals.update(tracks=1,equal_tracks=equal,A_segments=len(a),B_segments=len(b),
                              A_words=sum(len(v[2].split()) for v in a),B_words=sum(len(v[2].split()) for v in b),
                              equal_segment_rows=sum(x==y for x,y in zip(a,b)))
                stream+=1
            complete=len(track_hashes)==len(speakers)
            equal=all(a==b for a,b in track_hashes.values())
            if complete and equal:
                archive_counts.update({k:binding[k] for k in ('errors','length','insertions','deletions','substitutions')})
            meetings[sid]=dict(full_roster=complete,equal_observed_tracks=equal,normalized_track_hashes=track_hashes,
                               A_ref_sha256=binding['ref_sha256'],A_hyp_sha256=binding['hyp_sha256'])
    assert owner_hash.hexdigest()==prefix['ordered_ownership_sha256'] and stream==prefix['verified_unique_label_owners']
    assert totals['A_segments']==timing['totals']['A_segments'] and totals['B_segments']==timing['totals']['B_segments']
    assert 'torch' not in sys.modules and 'transformers' not in sys.modules
    sources=[model/'tokenizer.json',model/'tokenizer_config.json',fast,base,native/'utils/evaluation.py',
             native/'data/postprocess.py',norm/'basic.py',norm/'english.py',norm/'english.json',norm/'pre_english.json',
             archive_file,HERE/'prefix-timing.json',HERE/'prefix-word-registration.md',Path(__file__)]
    out=dict(B_batches=count,totals=totals,complete_identical_meetings=sum(r['full_roster'] and r['equal_observed_tracks'] for r in meetings.values()),
             complete_meetings=sum(r['full_roster'] for r in meetings.values()),archived_A_counts_on_identical_meetings=archive_counts,
             source_sha256={str(p):cached.sha(p) for p in sources},meetings=meetings,
             scope='Read-only comparison of existing tokens and A hypotheses. The error subtotal comes from A; no B scorer or new inference ran.')
    if challenge:
        by_track=[v for m in compared.values() for v in m.values()]
        assert sum(v['segments'] for v in by_track)==totals['B_segments'] and len(by_track)==stream
        out['challenge_normalization']=dict(source=cached.sha(challenge_receipt),design=cached.sha(HERE.parent/'normalization-registration.md'),segments=totals['B_segments'],
            native_words=totals['B_words'],challenge_words=sum(v['challenge_words'] for v in by_track),
            differing_rows=sum(len(v['changes']) for v in by_track),tracks_with_changes={
                sid:{speaker:r['changes'] for speaker,r in speakers.items() if r['changes']}
                for sid,speakers in compared.items() if any(r['changes'] for r in speakers.values())})
        print(out['challenge_normalization']['differing_rows'],'rows changed by the challenge normalizer')
    p=HERE/'prefix-words.json'
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(out,indent=1)+'\n')
    os.replace(temp,p)
    print(count,dict(totals),out['complete_identical_meetings'],dict(archive_counts))


def assert_binding(record,path,meta,origin):
    return (origin==(record['raw_run'],cached.sha(meta)) and cached.sha(path)==record['sha256'])


if __name__=='__main__':
    main()
