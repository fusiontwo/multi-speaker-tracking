"""Replay decoder-only text, prompt masking, timestamp stripping and truncation."""
import gzip,hashlib,json,re,sys
from pathlib import Path
from collections import Counter
import numpy as np
from transformers import AutoProcessor
from txt_norm import get_text_norm
from data.postprocess import truncate_at_repeating_ngram
from corpus import score,longest_loop,read
from runpy import run_path
out=Path(__file__).resolve().parent
base=out.parents[2]
norm=get_text_norm('whisper_nsf')
tok=AutoProcessor.from_pretrained(base/'.artifacts/models/dixtral',local_files_only=True).tokenizer
fixed=run_path(str(out/'corrected/src/data/postprocess.py'))['truncate_at_repeating_ngram']
roster={c['cut']:c for l in (out.parent/'asr-meetings.jsonl').read_text().splitlines() for c in json.loads(l)['cuts']}
items=read(out/'items.json')
def archive(name):
    if name=='prior_crop':
        r=read(out.parent/'mask-decode/reference-normalized.json')
        return r,[]
    folder=base/roster[items[name]['id']]['scored_files']
    return read(folder/'ref.json'),read(folder/'tcp_wer_hyp.json')
def crop():
    d=read(out.parent/'mask-decode/native-hypotheses.json')
    output=[]
    for b in d['batches']:
        for seq,g in zip(b['raw_sequences'],b['generated'],strict=True):
            p=seq[:b['inputs']['input_ids']['shape'][1]]
            s=d['speakers'][len(output)]
            output.append(dict(speaker=s['speaker'],new_ids=g['ids'],all_token_ids=seq,prompt_ids=p,eos=g['eos'],
                               raw=s['continuation'],release=s['official_text']))
    return output
def surface(text):
    # A declared sensitivity for both sides: retain internal apostrophes and
    # omit bracketed annotation tags. No contraction/number/filler expansion.
    text=re.sub(r'<[^>]*>|\[[^\]]*\]|\([^)]*\)',' ',text).lower().replace('’',"'")
    return ' '.join(re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*",text))
def original_reference(name,session):
    corpus='ami-sdm' if name=='ami' else 'nsf'
    cid=items['plaza' if name=='prior_crop' else name]['id']
    specs=read(out.parent/'asr-results.json')
    with gzip.open(base/specs[corpus]['manifest']) as f:
        c=next(v for v in map(json.loads,f) if v['id']==cid)
    result=[]
    for s in c['supervisions']:
        a=s['start']; b=a+s['duration']
        if name=='prior_crop' and not (6<=a and b<=20):continue
        result.append(dict(speaker=s['speaker'],session_id=session,start_time=a,end_time=b,words=s['text']))
    return result
def summarize(name,rows,partial=False):
    ref,arch=archive(name)
    target_speakers={r['speaker'] for r in rows}
    if partial:
        ref=[s for s in ref if s['speaker'] in target_speakers]
        arch=[s for s in arch if s['speaker'] in target_speakers]
    session=ref[0]['session_id']
    stages={'complete_sequence_with_prompt':[],'raw_continuation':[],'after_prompt_mask':[],
            'after_timestamp_strip':[],'after_release_truncation':[],'corrected_truncation':[]}
    speaker_stats={}
    for r in rows:
        spk=r['speaker'];full=r['all_token_ids'];prompt=r['prompt_ids'];ids=r['new_ids']
        assert full[:len(prompt)]==prompt and full[len(prompt):len(prompt)+len(ids)]==ids
        raw=tok.decode(ids,skip_special_tokens=True)
        assert raw==r['raw']
        sequence=np.array(full)
        pat=np.array([9909,1058,1262,34])
        positions=np.where((np.lib.stride_tricks.sliding_window_view(sequence,len(pat))==pat).all(axis=1))[0]
        for i in positions: sequence[i:i+len(pat)]=tok.pad_token_id
        stripped=tok.decode(sequence,skip_special_tokens=True)
        clean=re.sub(r'<\|\d+\.\d+\|>',' ',stripped)
        released=truncate_at_repeating_ngram(clean)
        assert released==r['release']
        values=[tok.decode(full,skip_special_tokens=True),raw,stripped,clean,released,fixed(clean)]
        for key,text in zip(stages,values,strict=True):
            stages[key].append(dict(speaker=spk,session_id=session,start_time=0,end_time=1,words=norm(text)))
        hyp=norm(raw).split()
        stats=dict(tokens=len(ids),eos=r['eos'],raw_words=len(raw.split()),normalized_raw_words=len(hyp),
                   masked_positions=positions.tolist(),prompt_tokens=len(prompt),
                   raw_loop=longest_loop(raw.lower().split()),normalized_loop=longest_loop(hyp),
                   stage_word_counts=dict(zip(stages,[len(norm(v).split()) for v in values])),
                   raw_equals_release=raw==released)
        if arch:
            a=next(s for s in arch if s['speaker']==spk)['words'].split()
            common=next((i for i,(w,v) in enumerate(zip(hyp,a)) if w!=v),min(len(hyp),len(a)))
            stats.update(archived_words=len(a),common_prefix_normalized_words=common,equals_archived=hyp==a)
        speaker_stats[spk]=stats
    original=original_reference(name,session)
    if partial: original=[s for s in original if s['speaker'] in target_speakers]
    for sp,st in speaker_stats.items():
        target_ref=[s for s in ref if s['speaker']==sp]
        st['same_target_raw_score']=score(target_ref,[s for s in stages['raw_continuation'] if s['speaker']==sp])
        st['same_target_release_score']=score(target_ref,[s for s in stages['after_release_truncation'] if s['speaker']==sp])
        if arch:st['same_target_archive_score']=score(target_ref,[s for s in arch if s['speaker']==sp])
    normalized=[dict(s,words=norm(s['words'])) for s in original]
    assert score(ref,stages['raw_continuation'])==score(normalized,stages['raw_continuation'])
    basic_ref=[dict(s,words=surface(s['words'])) for s in original]
    basic={stage:score(basic_ref,[dict(speaker=r['speaker'],session_id=session,start_time=0,end_time=1,
                                      words=surface(r[field])) for r in rows])
           for stage,field in [('raw_continuation','raw'),('release','release')]}
    return dict(coverage=list(speaker_stats),speaker_stats=speaker_stats,basic_orthographic_sensitivity=basic,
                scores={k:score(ref,h) for k,h in stages.items()},
                archive_score=score(ref,arch) if arch else None)
def main():
    name=sys.argv[1]
    rows=crop() if name=='prior_crop' else [json.loads(l) for l in (out/(name+'-raw.jsonl')).read_text().splitlines()]
    partial=sys.argv[2:]==['partial-pair']
    if partial:
        assert name=='plaza'
        rows=rows[:2]
        assert [r['speaker'] for r in rows]==items[name]['speakers'][:2]
    elif name!='prior_crop':assert [r['speaker'] for r in rows]==items[name]['speakers']
    d=summarize(name,rows,partial)
    (out/(name+('-pair' if partial else '')+'-stages.json')).write_text(json.dumps(d,indent=2)+'\n')
    print(name,d['scores']['raw_continuation'],d['scores']['after_release_truncation'])
if __name__=='__main__':main()
