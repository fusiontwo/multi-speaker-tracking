"""Paired organizer and fixed-speaker word scores on raw and newly recognized separated audio."""
import argparse
from collections import Counter
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from evaluation.io import digest, read_jsonl, write_jsonl
from evaluation.records import attach_prediction
from experiments.notsofar_native_actions import fixed_words
from experiments.notsofar_original_word_scorer import calc_wer
from experiments.notsofar_word_attribution import assign_words, timed_reference, NORMALIZE
from scripts.serial_experiments import save

M = Path('results/metrics')
OUT = M/'notsofar_adapted_separation'


def read(p):
    return json.loads(p.read_text())


def tokens(sid, words):
    return [dict(session_id=sid,words=x,speaker=r['speaker'],start_time=r['start_time'],end_time=r['end_time'])
            for r in words for x in NORMALIZE(r['words']).split()]


def main():
    p=argparse.ArgumentParser();p.add_argument('split',choices=['dev','test']);p.add_argument('device')
    a=p.parse_args();sid,device=a.device.split('/');tag=sid+'_'+device
    s=next(s for s in read_jsonl('results/manifests/sessions.jsonl')
           if (s['dataset'],s['split'],s['session'])==('notsofar',a.split,sid))
    raw=M/'notsofar_native_whisper'/a.split/a.device
    kd=M/'notsofar_device_adaptation'/a.split/a.device/'adapted'
    d=OUT/a.split/a.device
    initial=M/'notsofar_challenge_sc_nsd'/a.split/a.device
    metrics=read(initial/'metrics.json')['SC_initialized_NSD']
    records=attach_prediction(s,device,'initial',read(initial/'profiles.json')['SC_initialized_NSD'],metrics)
    adapted=read(kd/'profiles.json')['after']
    raw_words=[dict(words=r['word'],start_time=r['start'],end_time=r['end'],speaker='mix',session_id=tag)
               for r in read_jsonl(raw/'ctm.jsonl')]
    streams=[dict(words=r['word'],start_time=r['start'],end_time=r['end'],speaker=r['speaker'],session_id=tag)
             for r in read_jsonl(d/'words.jsonl')]
    raw_attributed=assign_words(raw_words,adapted)
    source=Path(s['utterances'][0]['annotation_source'])
    truth=pd.DataFrame(read(source));truth['meeting_id']=sid
    ref=timed_reference(s)
    results={};scores={};unmatched=[]
    with tempfile.TemporaryDirectory() as temp:
        for name,items in [('raw',raw_attributed),('enhanced',streams)]:
            normalized=tokens(sid,items)
            scores[name],extra=fixed_words(ref,normalized,metrics['mapping'],5)
            for r in extra:
                duplicates=[w for w in normalized if w['speaker']!=r['speaker'] and w['words']==r['words'] and
                            min(w['end_time'],r['end_time'])>max(w['start_time'],r['start_time'])]
                unmatched.append(dict(r,action=name,other_stream_same_word_overlaps=bool(duplicates)))
            # Organizer files retain its raw text and stream labels. An empty stream has no scored words.
            hypotheses=items or [dict(session_id=tag,words='',speaker='empty',start_time=0.,end_time=0.)]
            physical=(raw_words if name=='raw' else hypotheses) or hypotheses
            f=Path(temp)/(name+'.json');f.write_text(json.dumps(hypotheses))
            g=Path(temp)/(name+'_physical.json');g.write_text(json.dumps(physical))
            df=calc_wer(str(Path(temp)/name),str(f),str(g),truth,tn='chime8',collar=5,save_visualizations=False)
            x=df.iloc[0]
            results[name]=dict(errors=int(x.tcp_errors),words=int(x.tcp_length),sub=int(x.tcp_substitutions),
                       delete=int(x.tcp_deletions),ins=int(x.tcp_insertions),tcORC=int(x.tcorc_errors))
    control=next(q for q in read(kd/'organizer'/a.split/sid/'scores.json')['conditions'] if q['profile']=='after')
    if (results['raw']['errors'],results['raw']['words'])!=(control['tc_errors'],control['tc_words']):
        raise ValueError('Raw comparator differs from the existing organizer score')
    if results['raw']['words']!=results['enhanced']['words']:raise ValueError('Different reference')
    rows=[]
    for turn in records:
        u=turn['utterance_id'];raw_score=scores['raw'][u];enh=scores['enhanced'][u]
        n=sum(raw_score.values())
        if sum(enh.values())!=n:raise ValueError('Changed turn reference')
        rc,ec=raw_score['correct'],enh['correct']
        old=n>0 and rc==n;new=n>0 and ec==n
        rows.append(dict(utterance_id=u,speaker=turn['ground_truth_speaker'],session=sid,device=device,
                start=turn['start'],end=turn['end'],overlap_ratio=turn['overlap_ratio'],
                initial_coverage=turn['mapped_activity_recall'],initially_missed=turn['utterance_level_miss'],
                reference_tokens=n,raw_correct=rc,enhanced_correct=ec,raw_deletions=raw_score['del'],
                enhanced_deletions=enh['del'],raw_substitutions=raw_score['sub'],enhanced_substitutions=enh['sub'],
                raw_all_words=old,enhanced_all_words=new,lexically_gained=(not old and new),lexically_damaged=(old and not new)))
    out=pd.DataFrame(rows);out.to_csv(d/'turn_word_transitions.csv',index=False)
    write_jsonl(d/'unmatched_words.jsonl',unmatched);hits=Counter(r['action'] for r in unmatched)
    summary=dict(session=sid,device=device,reference_words=results['raw']['words'],raw_errors=results['raw']['errors'],
        enhanced_errors=results['enhanced']['errors'],organizer=results,reference_word_timed_tokens=int(out.reference_tokens.sum()),
        turns=len(out),initially_missed=int(out.initially_missed.sum()),initially_all_words=int(out.raw_all_words.sum()),
        newly_all_words=int(out.lexically_gained.sum()),damaged_all_words=int(out.lexically_damaged.sum()),
        newly_all_words_on_initial_misses=int((out.initially_missed & out.lexically_gained).sum()),
        fixed_identity_word_insertions=dict(hits),lexical_scorer_sha256=digest(__file__),
        reference_sha256=digest(source),control_sha256=digest(kd/'organizer'/a.split/sid/'scores.json'),
        definition='A reference-word gain requires all normalized reference words to be correctly aligned on the fixed identity. Unmatched insertions are retained separately. Overlapping identical tokens in different streams are potential duplicates and require acoustic review.')
    save(d/'scores.json',summary)


if __name__=='__main__':
    main()
