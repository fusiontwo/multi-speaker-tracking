"""Trace unique source phrases through every original target output on verified utterances."""
from collections import Counter
import gzip
import json
from pathlib import Path
import numpy as np
import pandas as pd
from baselines.patse.transcribe import tokens
from evaluation.io import digest,read_jsonl
from experiments.figures import plt,save
from experiments.replay_verified_words import SOURCE,MIX

OUT=Path('results/metrics/replay_phrase_attribution')
CLASSES=['intended_only','intended_and_other','other_only','absent']


def phrases(words,n):
    return [tuple(words[j:j+n]) for j in range(len(words)-n+1)]


def classify(slot,outputs,phrase):
    present=[k for k,z in outputs.items() if phrase in z]
    if slot in present:return ('intended_only' if len(present)==1 else 'intended_and_other'),present
    return ('other_only' if present else 'absent'),present


def main():
    m=json.loads((MIX/'summary.json').read_text())
    if (m['sessions'],m['recordings'],m['target_rows'])!=(65,260,616):raise ValueError('Complete original cohort required')
    verified={(r['session'],r['slot']):r for r in read_jsonl(SOURCE/'streams.jsonl')}
    declared=Path('configs/replay_phrase_attribution.json')
    spec=json.loads(declared.read_text());offset=spec['clock_seconds'];minimum=spec['minimum_intersection_seconds']
    sources=read_jsonl(MIX/'target_scores.jsonl')
    by_rec={}
    for row in sources:by_rec.setdefault(row['recording'],{})[row['slot']]=row
    OUT.mkdir(exist_ok=True)
    f=OUT/'phrases.jsonl.gz';entries=[]
    with gzip.open(f,'wt') as evidence:
        for key,targets in sorted(by_rec.items()):
            native=json.loads((MIX/'recordings'/(Path(key).stem+'.json')).read_text())
            for n in spec['phrase_lengths']:
                vocab=Counter(p for t in targets.values() for p in phrases(t['reference'],n))
                segs={k:[(seg['start'],seg['end'],set(phrases(tokens(seg['text']),n))) for seg in z['segments']] for k,z in native['asr'].items()}
                for slot,t in targets.items():
                    v=verified[t['session'],slot]
                    if v['path']!=t['clean_path']:raise ValueError('Different verified target')
                    for u in v['segments']:
                        if not u['accepted']:continue
                        a,b=u['start']+offset,u['end']+offset
                        timed={k:{p for lo,hi,words in vals if min(b,hi)-max(a,lo)>=minimum for p in words}
                               for k,vals in segs.items()}
                        raw=timed.pop('raw')
                        for j,p in enumerate(phrases(u['text'],n)):
                            if vocab[p]!=1:continue
                            outcome,present=classify(slot,timed,p)
                            duplicate=len(present)>1
                            record=dict(session=t['session'],recording=key,slot=slot,uid=u['uid'],start_s=a,end_s=b,n=n,word_index=j,
                                phrase=' '.join(p),channels=[0,1,2,3],raw_present=p in raw,output_slots=present,category=outcome,
                                duplicated_across_streams=duplicate,roster_size=len(targets))
                            evidence.write(json.dumps(record)+'\n')
                            entries.append((t['session'],key,n,p in raw,outcome,duplicate))
    frame=pd.DataFrame(entries,columns=['session','recording','n','raw','category','duplicated'])
    rows=[]
    for (n,raw),s in frame.groupby(['n','raw']):
        design=s.groupby(['session','category']).size().unstack(fill_value=0).reindex(columns=CLASSES,fill_value=0)
        group=design.to_numpy()
        draws=group[np.random.default_rng(2026).integers(0,len(group),(2000,len(group)))].sum(axis=1)
        conf=np.quantile(draws/draws.sum(axis=1,keepdims=True),[.025,.975],axis=0)
        for i,c in enumerate(CLASSES):
            rows.append(dict(n=int(n),raw_present=bool(raw),category=c,count=int(group[:,i].sum()),total=len(s),
                fraction=float(group[:,i].sum()/len(s)),low=float(conf[0,i]),high=float(conf[1,i]),dialogues=len(design),recordings=s.recording.nunique()))
    table=pd.DataFrame(rows);table.to_csv(OUT/'summary.csv',index=False)
    primary=table[table.n==spec['primary_words']]
    fig,ax=plt.subplots(figsize=(6.5,2.9),layout='constrained')
    labels=['Intended only','Intended + other','Other only','Absent']
    x=np.arange(4)
    for present,off,color,label in [(True,-.15,'#316c80','Present in raw'),(False,.15,'#bd754d','Missing in raw')]:
        v=primary[primary.raw_present==present].set_index('category').loc[CLASSES]
        ax.errorbar(x+off,100*v.fraction,yerr=[100*(v.fraction-v.low).clip(lower=0),100*(v.high-v.fraction).clip(lower=0)],
            fmt='o' if present else 's',color=color,capsize=3,label=label)
    ax.set_xticks(x,labels);ax.set(ylabel='Unique phrase instances (%)',ylim=(-3,103));ax.grid(axis='y',alpha=.15);ax.legend(frameon=False,ncols=2,fontsize=8)
    save(fig,'replay_wrong_stream_phrases','Exact four-word phrases that occur once across the complete source texts for a dialogue and lie within acoustically verified original utterances. Each phrase is searched within native ASR segments overlapping its source utterance by at least 150 ms. Results are split by whether the raw-channel recognizer contains the phrase. The right speaker ID is the supplied target direction. Intervals resample dialogues. Overlapping phrases and repeated physical placements are dependent. Wrong-stream text and duplication measure transcription attribution. They cannot establish hallucinated acoustic content.',table)
    result=dict(source_recordings=260,three_to_five_rows=len(frame),primary_phrase_instances=int((frame.n==spec['primary_words']).sum()),
        primary_dialogues=frame[frame.n==spec['primary_words']].session.nunique(),conditions=rows,primary_words=spec['primary_words'],
        config_sha256=digest(declared),source_scores_sha256=digest(MIX/'target_scores.jsonl'),original_refs_sha256=digest(SOURCE/'streams.jsonl'),
        observations_sha256=digest(f),table_sha256=digest(OUT/'summary.csv'),code_sha256=digest(__file__),
        scope='Exploratory trace added after seeing aggregate transfer and initial utterance evidence. Frozen string/time rules do not require learned thresholds. Overlapping n-grams are dependent. Other-only output records an identifiable phrase on a wrong target stream, not a diarization identity swap or the specific acoustic cause.')
    (OUT/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(primary.to_string(index=False))


if __name__=='__main__':
    main()
