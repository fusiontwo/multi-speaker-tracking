"""Exact lexical recovery and damage on prespecified, matched original replay dialogues."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluation.intervals import duration,intersect,merge
from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.replay_patse_scoring import count
from experiments.replay_verified_words import CLOCK_OFFSETS,SOURCE,MIX,transcript
from experiments.figures import plt,save

GEOM=Path('results/metrics/patse_replay_geometric/full_streamed')


def analyze(frame,actions):
    summaries=[]
    for (shift,overlap),g in frame.groupby(['clock_s','overlap']):
        valid=g[g.clear]
        if valid.empty:continue
        for action in actions+(['oracle_any'] if len(actions)>1 else []):
            exact=valid[['raw_exact']+[a+'_exact' for a in actions]].any(axis=1) if action=='oracle_any' else valid[action+'_exact']
            recovered=~valid.raw_exact & exact
            lost=valid.raw_exact & ~exact
            cluster=pd.DataFrame(dict(session=valid.session,correct=recovered,miss=~valid.raw_exact,
                                      damaged=lost,good=valid.raw_exact)).groupby('session').sum()
            vals=cluster.to_numpy(dtype=float)
            sums=vals[np.random.default_rng(2026).integers(0,len(vals),(2000,len(vals)))].sum(1)
            def fraction(a,b):
                if np.count_nonzero(vals[:,b])<2:return None
                sample=sums[sums[:,b]>0]
                return np.quantile(sample[:,a]/sample[:,b],[.025,.975]).tolist() if len(sample) else None
            summaries.append(dict(clock_s=float(shift),overlap=bool(overlap),action=action,eligible_instances=len(g),
                unambiguous=len(valid),clusters=len(cluster),raw_inexact=int((~valid.raw_exact).sum()),
                raw_exact=int(valid.raw_exact.sum()),correct_recovery=int(recovered.sum()),newly_damaged=int(lost.sum()),
                recovery_recall_CI95=fraction(0,1),damage_rate_CI95=fraction(2,3)))
    return summaries


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cohort',choices=['first32','whole'],required=True)
    a=p.parse_args()
    family={'empirical':MIX}
    if a.cohort=='whole':family['geometry']=GEOM
    plan=json.loads((MIX/'protocol.json').read_text())
    chosen=sorted(plan['evaluation'])[:32] if a.cohort=='first32' else sorted(plan['evaluation'])
    if len(chosen)!=(32 if a.cohort=='first32' else 65):raise ValueError('Original cohort size changed')
    if a.cohort=='whole' and any(not (p/'inference_complete.json').is_file() for p in family.values()):
        raise ValueError('Both complete registered actions required')
    dest=Path('results/metrics/replay_matched_actions')/a.cohort;dest.mkdir(exist_ok=True,parents=True)
    protocol=dict(cohort=chosen,selection='First 32 by lexical session key of 65 prespecified held-out dialogues, four placements each, or the complete cohort. Eligibility and model settings cannot depend on observed prediction accuracy.',
        actions=list(family),raw_channel=0,extraction_channels=[0,1,2,3],primary_clock_s=.03,clock_s=CLOCK_OFFSETS,
        transcript='Exact original sentence after fixed token normalization, using original ASR-segment midpoint and 150ms crossing rule. Primary estimates require all compared outputs to have unambiguous boundaries. Raw hypotheses may be shared by overlapping targets. Absolute numbers and excluded denominators are retained.',
        refs_sha256=digest(SOURCE/'streams.jsonl'),cohort_parent_sha256=digest(MIX/'protocol.json'),
        decoder_sha256=digest('experiments/replay_verified_words.py'),runner_sha256=digest(__file__))
    lock=dest/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError('Registered analysis changed')
    lock.write_text(json.dumps(protocol,indent=2)+'\n')
    refs={(r['session'],r['slot']):r for r in read_jsonl(SOURCE/'streams.jsonl') if r['session'] in chosen}
    activities={r['path']:r['reference_activity'] for r in read_jsonl('results/metrics/patse_original_asr/clean_sources.jsonl')}
    registry={k:[] for k in chosen}
    for file in sorted((MIX/'recordings').glob('*.json')):
        r=json.loads(file.read_text())
        if r['session'] in registry:registry[r['session']].append(file)
    if any(len(files)!=4 for files in registry.values()):raise ValueError('Await all four physical placements of each registered dialogue')
    rows=[];receipt_hashes={}
    for ses,files in registry.items():
        slots={k:v for (s,k),v in refs.items() if s==ses}
        for prior_file in files:
            runs={}
            for tag,base in family.items():
                file=base/'recordings'/prior_file.name
                r=json.loads(file.read_text())
                if r['protocol_sha256']!=digest(base/'inference_protocol.json') or r['input_sha256']!=plan['file_map'][r['recorded_path']]:
                    raise ValueError('Changed corpus or prediction protocol')
                receipt_hashes[str(file)]=digest(file);runs[tag]=r
            prior=runs['empirical']
            if any(r['asr']['raw']!=prior['asr']['raw'] or r['session']!=ses for r in runs.values()):raise ValueError('Mismatched raw control')
            for slot,v in slots.items():
                for r in runs.values():
                    if r['targets'][slot]['sha256']!=r['asr'][slot]['input_sha256']:raise ValueError('Waveform/transcript mismatch')
                own=activities[v['path']]
                other=merge(iv for s,z in slots.items() if s!=slot for iv in activities[z['path']])
                for u in v['segments']:
                    if not u['accepted']:continue
                    window=[[u['start'],u['end']]]
                    active=intersect(window,own);over=duration(intersect(active,other))
                    for shift in CLOCK_OFFSETS:
                        start=u['start']+shift;end=u['end']+shift
                        texts={'raw':prior['asr']['raw']}
                        texts.update({k:r['asr'][slot] for k,r in runs.items()})
                        rec=dict(dataset='LibriReplay-DOA',session=ses,recording=prior['recorded_path'],speaker=v['speaker'],
                            slot=slot,uid=u['uid'],start_s=start,end_s=end,duration_s=end-start,clock_s=shift,
                            speaker_active_s=duration(own),speaker_count=len(slots),overlap=over>0,overlap_s=over,
                            reference_active_s=duration(active),reference=u['text'],clear=True,source_sha256=u['flac_sha256'])
                        for action,output in texts.items():
                            hyp,unclear=transcript(output['segments'],start,end)
                            scores=count(u['text'],hyp)
                            rec.update({action+'_hypothesis':hyp,action+'_ambiguous':unclear,
                                        action+'_exact':scores['errors']==0,action+'_word_errors':scores['errors'],
                                        action+'_insertions':scores['insertions']})
                            rec['clear'] &= not unclear
                            if action!='raw':
                                timings=runs[action]['targets'][slot]
                                rec[action+'_full_stream_s']=timings['seconds']+output['vad_seconds']+output['asr_seconds']
                                rec[action+'_extraction_peak_gpu_bytes']=timings['peak_bytes']
                        rows.append(rec)
    expected=4*sum(s['accepted'] for r in refs.values() for s in r['segments'])
    if len(rows)!=expected*len(CLOCK_OFFSETS):raise ValueError('Missing original utterance placements')
    f=pd.DataFrame(rows)
    summary=analyze(f,list(family))
    file=dest/'instances.jsonl';write_jsonl(file,rows)
    d=dict(registered_dialogues=len(chosen),recordings=sum(map(len,registry.values())),verified_target_instances=expected,
        unique_utterance_ids=f.uid.nunique(),registered_actions=list(family),conditions=summary,
        protocol_sha256=digest(lock),records_sha256=digest(file),input_receipts=receipt_hashes,
        limits='Conditional on known target directions, verified dry-source utterance identity and registration. Repeated source text or speaker across dialogues can reduce effective sample size. The upper bound selects any correct transcript including raw using ground truth. Confidence intervals are suppressed when fewer than two dialogues contribute to the denominator. The stored cost is a full target stream under concurrent GPU load. No sliced-utterance cost is inferred.')
    (dest/'summary.json').write_text(json.dumps(d,indent=2)+'\n')
    view=pd.DataFrame([v for v in summary if v['clock_s']==.03])
    fig,ax=plt.subplots(figsize=(5.6,2.9),layout='constrained')
    x=np.arange(len(view))
    for side,key,den,color,title in [(-1,'correct_recovery','raw_inexact','#347a76','Correct recovery / initially inexact'),(1,'newly_damaged','raw_exact','#a85454','Damage / initially exact')]:
        heights=100*view[key]/view[den].replace(0,np.nan)
        bars=ax.bar(x+side*.16,heights,width=.30,color=color,label=title)
        for bar,(num,base) in zip(bars,view[[key,den]].itertuples(index=False,name=None)):
            ax.annotate(f'{num}/{base}' if base else 'No cases',(bar.get_x()+bar.get_width()/2,bar.get_height() if base else 0),xytext=(0,3),textcoords='offset points',ha='center',fontsize=7)
    ax.set_xticks(x,[('Overlap' if v.overlap else 'Solo')+('\n'+v.action if len(family)>1 else '') for v in view.itertuples()]);ax.set_ylabel('Conditional rate (%)')
    ax.set_xlim(-.55,len(view)-.45);ax.set_ylim(0,115);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
    ax.legend(frameon=False,fontsize=7,loc='upper left',bbox_to_anchor=(0,1.16),ncol=2)
    save(fig,'replay_word_recovery_damage_'+a.cohort,f'Exact-transcript recovery and damage after target extraction on {len(chosen)} registered original replay dialogues. Numerators and condition-specific denominators are shown above the bars. Bars score matching original words on utterances with unambiguous segment boundaries for every compared action. A missing denominator is labeled explicitly. Overlap uses the original playback activity. Four physical placements repeat each available source utterance. Intervals at alternative clock offsets and dialogue-cluster intervals are in the source table.',pd.DataFrame(summary))
    print(view.to_string(index=False),flush=True)


if __name__=='__main__':main()
