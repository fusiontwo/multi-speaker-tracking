"""Word recovery and damage on acoustically verified original utterances."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluation.intervals import duration, intersect, merge
from evaluation.io import digest,read_jsonl,write_jsonl
from experiments.replay_patse_scoring import count
from baselines.patse.transcribe import tokens

SOURCE=Path('results/metrics/replay_utterance_references')
MIX=Path('results/metrics/patse_replay_transfer')
OUT=Path('results/metrics/replay_verified_words')
# These values are fixed from only the 3 calibration dialogues. +/-30ms explores clock uncertainty.
CLOCK_OFFSETS=[0.,.030,.060]
EDGE=.150


def transcript(segments,start,end):
    words=[]
    ambiguous=False
    for seg in segments:
        tok=tokens(seg['text'])
        if not tok:continue
        a,b=seg['start'],seg['end']
        shared=max(0.,min(b,end)-max(a,start))
        if not shared:continue
        if shared>EDGE and (b-a-shared)>EDGE:
            ambiguous=True
        if start<=(a+b)*.5<end:words.extend(tok)
    return words,ambiguous


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--progress',action='store_true')
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    refs=read_jsonl(SOURCE/'streams.jsonl')
    registry=json.loads((MIX/'protocol.json').read_text())
    selected=set(registry['evaluation'])
    by_ref={(r['session'],r['slot']):r for r in refs if r['session'] in selected}
    targets=[s for r in by_ref.values() for s in r['segments'] if s['accepted']]
    clean={(r['session'],r['speaker']):r for r in read_jsonl('results/metrics/patse_original_asr/clean_sources.jsonl') if r['session'] in selected}
    protocol=dict(source_sha256=digest(SOURCE/'streams.jsonl'),cohort_sha256=digest(MIX/'protocol.json'),
        asr_sha256=digest(MIX/'inference_protocol.json'),source_boundary='Only waveform-verified complete canonical original transcriptions. Same-source intervals use conservative dry-source timing. Target position supplied from frozen non-evaluation calibration. No reference information influences the stored separation or ASR.',
        assignment='Add 30 ms common playback-to-array offset estimated on calibration. 0/60 ms sensitivity. Attribute complete nonempty ASR VAD segments by midpoint. A segment with >150ms on BOTH sides of the utterance boundary makes the paired score ambiguous; keep its row but exclude from primary exact/error totals. No ASR word timestamps are manufactured.',
        overlap='Original per-target activity intervals over the verified clean-source support. The raw mixture is a single output; overlapping speaker-target rows may share its text. Primary isolate solo utterances separately. Scored events concern transcript recovery conditional on known target and bounds.',
        recovery='Exact canonical word sequence after an initially inexact raw transcript. Damage is a newly incorrect previously exact transcript. Excess insertions and references missing before both actions have separate counts.',
        timing_scope='Native separation and ASR times are for a complete target stream. A single timed utterance action was not measured.',
        candidate_utterance_instances=len(targets)*4,clock_offsets=CLOCK_OFFSETS,edge_seconds=EDGE,code_sha256=digest(__file__))
    lock=OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError('Lexical scoring protocol changed')
    lock.write_text(json.dumps(protocol,indent=2)+'\n')
    inputs=list((MIX/'recordings').glob('*.json'))
    if not args.progress and (not (MIX/'inference_complete.json').is_file() or len(inputs)!=260):raise ValueError('Full 260-recording cohort must finish')
    records=[]
    for file in sorted(inputs):
        pred=json.loads(file.read_text())
        if pred['protocol_sha256']!=protocol['asr_sha256']:raise ValueError('Mix inference receipt mismatch')
        session=pred['session']
        activities={k[1]:r['reference_activity'] for k,r in clean.items() if k[0]==session}
        for slot,timing in pred['targets'].items():
            true=by_ref[session,slot]
            asr=pred['asr'][slot]
            if asr['input_sha256']!=timing['sha256']:raise ValueError('Wrong extracted speech stream')
            other=merge(i for k,ivs in activities.items() if k!=slot for i in ivs)
            for u in true['segments']:
                if not u['accepted']:continue
                window=[[u['start'],u['end']]]
                own=intersect(window,activities[slot]);active=duration(own)
                ov=duration(intersect(own,other))
                for shift in CLOCK_OFFSETS:
                    a,b=u['start']+shift,u['end']+shift
                    raw,raw_unclear=transcript(pred['asr']['raw']['segments'],a,b)
                    processed,est_unclear=transcript(asr['segments'],a,b)
                    initial=count(u['text'],raw);after=count(u['text'],processed)
                    records.append(dict(dataset='LibriReplay-DOA',session=session,recording=pred['recorded_path'],location=pred['location'],
                        utterance=u['uid'],slot=slot,speaker=true['speaker'],start_s=a,end_s=b,duration_s=b-a,
                        clock_s=shift,speaker_activity_s=duration(activities[slot]),roster=len(activities),
                        overlap_s=ov,reference_active_s=active,overlap_fraction=ov/active if active else None,
                        reference=u['text'],raw_hypothesis=raw,extracted_hypothesis=processed,
                        raw_boundary_ambiguous=raw_unclear,extracted_boundary_ambiguous=est_unclear,
                        unambiguous=not(raw_unclear or est_unclear),raw_errors=initial['errors'],after_errors=after['errors'],
                        raw_insertions=initial['insertions'],after_insertions=after['insertions'],raw_empty=not raw,
                        recovered_exact=initial['errors']>0 and after['errors']==0,
                        newly_damaged=initial['errors']==0 and after['errors']>0,reference_words=after['words'],
                        source_cosine=u['cosine'],original_sha256=u['flac_sha256'],action='28-update PATSE, empirically calibrated target phase',
                        raw_channels=[0],extraction_channels=[0,1,2,3],target_stream_model_s=timing['seconds'],
                        target_stream_asr_s=asr['vad_seconds']+asr['asr_seconds'],target_stream_peak_allocated_bytes=timing['peak_bytes']))
    if args.progress:
        print(len(inputs),'recordings;',sum(r['clock_s']==.03 for r in records),'reference instances encountered of',len(targets)*4);return
    if len(records)!=len(targets)*4*3:raise ValueError('Incomplete target word sensitivity cohort')
    write_jsonl(OUT/'scored_utterances.jsonl',records)
    data=pd.DataFrame(records)
    conditions=[]
    for clock,frame in data.groupby('clock_s'):
        for cohort,t in [('all',frame),('solo',frame[frame.overlap_fraction==0]),('overlap',frame[frame.overlap_fraction>0])]:
            clear=t[t.unambiguous]
            if clear.empty:continue
            g=clear.groupby('session')[['recovered_exact','newly_damaged','reference_words','raw_errors','after_errors']].sum()
            v=g.to_numpy(dtype=float)
            dr=np.random.default_rng(2026).integers(0,len(v),(2000,len(v)))
            sums=v[dr].sum(1)
            diff=(sums[:,4]-sums[:,3])/sums[:,2]
            conditions.append(dict(clock_s=clock,scope=cohort,all_instances=len(t),unambiguous_instances=len(clear),
                dialogues=len(g),initially_inexact=int((clear.raw_errors>0).sum()),initially_exact=int((clear.raw_errors==0).sum()),
                recoveries=int(clear.recovered_exact.sum()),damaged=int(clear.newly_damaged.sum()),
                raw_empty=int(clear.raw_empty.sum()),reference_words=int(clear.reference_words.sum()),
                raw_WER=clear.raw_errors.sum()/clear.reference_words.sum(),target_WER=clear.after_errors.sum()/clear.reference_words.sum(),
                delta_WER_ci95=np.quantile(diff,[.025,.975]).tolist()))
    (OUT/'summary.json').write_text(json.dumps(dict(conditions=conditions,source_utterance_instances=len(targets)*4,
        primary_clock_s=.030,protocol_sha256=digest(lock),scored_rows_sha256=digest(OUT/'scored_utterances.jsonl'),
        limitations='One pilot model; repeated replay settings and source utterances; segment-level times only. Boundary exclusions and transcript retrieval are selective. Raw output in overlap can appear in different target rows. No claim of causal isolation or system-level damage prevention.'),indent=2)+'\n')
    print(pd.DataFrame(conditions).to_string(index=False))


if __name__=='__main__':main()
