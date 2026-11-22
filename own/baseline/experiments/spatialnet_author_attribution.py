"""Determine whether a selected trained stream carries words unique to a concurrent speaker's transcript."""
from collections import defaultdict
import json
from pathlib import Path
import re
import pandas as pd
from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.spatialnet_author_demos import OUT,inputs


def tokens(words):
    return tuple(w.upper() for w in words if w.upper() not in ('<NOISE>','<SPOKEN_NOISE>'))


def grams(words,n=4):
    return {words[i:i+n] for i in range(len(words)-n+1)}


def main():
    sources=inputs()
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss'}
    cases=[r for r in read_jsonl(OUT/'matched.jsonl') if r['scope']=='author_anchor']
    decoded={(r['example'],r['key'],r['action']):r for r in read_jsonl(OUT/'outputs.jsonl')}
    scored={(r['example'],r['key'],r['action']):r for r in read_jsonl(OUT/'scored.jsonl')}
    ledger=[];records=[]
    for r in cases:
        sid=r['session'];s=sessions[sid];anchor=next(v for v in s['utterances'] if v['utterance_id']==r['manifest_utterance_id'])
        target=sources[r['key']]['reference'];candidates=defaultdict(dict)
        for j,u in enumerate(s['utterances']):
            overlap=min(anchor['end'],u['end'])-max(anchor['start'],u['start'])
            if u['speaker']==anchor['speaker'] or overlap<=0:continue
            uid=sid+'_utterance_'+str(j);other=sources[uid]
            for g in grams(tokens(other['reference'])):
                candidates[g][uid]=dict(speaker=u['speaker'],shared_seconds=overlap,
                    fully_contained=anchor['start']<=u['start'] and u['end']<=anchor['end'])
        anchorgrams=grams(tokens(target))
        for method in ('small','large'):
            for policy in ('margin','oracle'):
                prediction=scored[r['example'],r['key'],method+'_'+policy]
                j=prediction['stream'];hyp=decoded[r['example'],r['key'],method+'_'+str(j)]
                tally=defaultdict(int)
                for g in sorted(grams(tokens(hyp['text']))):
                    inside=g in anchorgrams;alternatives=candidates.get(g,{})
                    region='both' if inside and alternatives else 'target_only' if inside else 'other_only' if alternatives else 'unsupported'
                    tally[region]+=1
                    ledger.append(dict(example=r['example'],target=r['key'],split=r['split'],model=method,choice=policy,stream=j,
                        phrase=' '.join(g),support=region,other_utterances=alternatives))
                records.append(dict(example=r['example'],split=r['split'],target=r['key'],model=method,choice=policy,stream=j,
                    edits=prediction['errors'],words=prediction['words'],decoded_margin=hyp['margin'],
                    total=sum(tally.values()),**{label:tally[label] for label in ['target_only','other_only','both','unsupported']}))
    write_jsonl(OUT/'phrase_support.jsonl',ledger);table=pd.DataFrame(records)
    table.to_csv(OUT/'attribution_by_example.csv',index=False)
    vals=[]
    for (split,model),s in table.groupby(['split','model']):
        x=s[s.choice.eq('margin')].set_index('example');y=s[s.choice.eq('oracle')].set_index('example');switched=x.stream.ne(y.stream)
        vals.append(dict(split=split,model=model,anchors=len(x),changed_streams=int(switched.sum()),
            worsened_edits=int(x.edits.gt(y.edits).sum()),selected_other_exclusive=int(x.other_only.sum()),
            oracle_other_exclusive=int(y.other_only.sum()),selected_target_exclusive=int(x.target_only.sum()),oracle_target_exclusive=int(y.target_only.sum()),
            switched_with_other_exclusive=int((switched & x.other_only.gt(0)).sum()),
            switched_with_more_other_exclusive=int((switched & x.other_only.gt(y.other_only)).sum()),
            switched_with_extra_errors_and_other_exclusive=int((switched & x.edits.gt(y.edits) & x.other_only.gt(0)).sum())))
    summary=dict(results=vals,matched_scores_sha256=digest(OUT/'scored.jsonl'),ledger_sha256=digest(OUT/'phrase_support.jsonl'),
        table_sha256=digest(OUT/'attribution_by_example.csv'),code_sha256=digest(__file__),
        scope='Every distinct decoded four-word sequence per anchor and policy. An other-only phrase occurs in a concurrent different-speaker transcript and is absent from the full target text. Reference utterance overlap is known, exact word time for partially contained utterances is unavailable. A string match cannot by itself certify a physical separation artifact. Choices with no decoded 4-gram are kept.')
    (OUT/'attribution.json').write_text(json.dumps(summary,indent=2)+'\n');print(vals)


if __name__=='__main__':main()
