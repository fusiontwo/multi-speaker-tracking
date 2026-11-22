"""Account for official tcpWER errors, overlapping duplicate words and input-segment coverage."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path

import meeteval
import numpy as np
import pandas as pd
import soundfile as sf
from meeteval.wer.wer.time_constrained import align

from evaluation.intervals import by_speaker,activity_segments
from evaluation.io import read_jsonl,write_jsonl,digest
from evaluation.metrics import diarization
from experiments.mca_rttm_words import ROOT,read,df_to_seglst,get_txt_norm
from scripts.serial_experiments import save

NORMALIZE=get_txt_norm('chime8')


def overlap(a,b):
    return min(a['end'],b['end'])>max(a['start'],b['start'])


def duplicate_pairs(tokens):
    by_word=defaultdict(list)
    for i,w in enumerate(tokens):by_word[w['word']].append(i)
    pairs=[]
    for group in by_word.values():
        group.sort(key=lambda i:tokens[i]['start'])
        for j,i in enumerate(group):
            for k in group[j+1:]:
                if tokens[k]['start']>=tokens[i]['end']:break
                if tokens[i]['speaker']!=tokens[k]['speaker'] and overlap(tokens[i],tokens[k]):pairs.append((i,k))
    return pairs


def scored_tokens(folder,truth,expected):
    ref=df_to_seglst(truth).map(lambda r:dict(r,words=NORMALIZE(r['words'])))
    words=read_jsonl(folder/'words.jsonl')
    hyp=meeteval.io.SegLST([dict(r,words=NORMALIZE(r['words']),original_start=r['start_time'],original_end=r['end_time'])
                            for r in words])
    official=meeteval.wer.tcpwer(reference=ref,hypothesis=hyp,collar=5)[truth.session_id.iloc[0]]
    counts=Counter();tokens=[]
    for src,track in official.assignment:
        l=ref.filter(lambda r:r['speaker']==src)
        h=hyp.filter(lambda r:r['speaker']==track)
        for a,b in align(l,h,collar=5,style='seglst'):
            kind='insertions' if a is None else 'deletions' if b is None else 'correct' if a['words']==b['words'] else 'substitutions'
            counts[kind]+=1
            if b is not None:
                tokens.append(dict(speaker=track,mapped_reference=src,word=b['words'],start=float(b['original_start']),
                                   end=float(b['original_end']),error=kind))
    for kind in ('insertions','deletions','substitutions'):
        if counts[kind]!=expected[kind]:raise ValueError(f'Different organizer edit count: {kind} {counts} {expected}')
    return counts,tokens,official.assignment


def main(root):
    out=root/'rttm_asr';paired=read(out/'summary.json');plan=read(out/'protocol.json');sid=plan['session']
    sidtag=sid+'_'+plan['recording']
    session=next(s for s in read_jsonl('results/manifests/sessions.jsonl') if s['session']==sid and s['dataset']=='notsofar')
    ann=Path(session['utterances'][0]['annotation_source']);annot=read(ann);truth=pd.DataFrame(annot);truth['session_id']=sidtag
    gt=[dict(speaker=r['speaker_id'],word=t,start=a,end=b) for r in annot for w,a,b in r['word_timing'] for t in NORMALIZE(w).split()]
    boundaries={}
    for name in ('raw','separated'):
        sig=paired[name]
        for fname,key in [('inputs.jsonl','inputs'),('words.jsonl','words')]:
            if digest(out/name/fname)!=sig[key]:raise ValueError('Unverified scored input')
        boundaries[name]=[{k:r[k] for k in ('speaker','start_sample','end_sample')} for r in read_jsonl(out/name/'inputs.jsonl')]
    if boundaries['raw']!=boundaries['separated']:raise ValueError('ASR crops differ')
    crop=[dict(speaker=r['speaker'],start=r['start_sample']/16000,end=r['end_sample']/16000) for r in boundaries['raw']]
    d=diarization(session['utterances'],crop,session['uem'])
    cover=Counter()
    for w in gt:
        mid=(w['start']+w['end'])/2
        mapped={d['mapping'].get(r['speaker']) for r in crop if r['start']<=mid<r['end']}
        cover['correct_track' if w['speaker'] in mapped else 'only_other_track' if mapped else 'outside_all_crops']+=1
    per_speaker=Counter(w['speaker'] for w in gt)
    unenrolled={k:v for k,v in per_speaker.items() if k not in set(d['mapping'].values())}
    summary={}
    for name in ('raw','separated'):
        counts,tokens,assignment=scored_tokens(out/name,truth,paired[name])
        pairs=duplicate_pairs(tokens);by_token=defaultdict(list)
        for i,j in pairs:by_token[i].append(j);by_token[j].append(i)
        suspect=set();natural=set()
        for i,partners in by_token.items():
            r=tokens[i]
            matching=[w for w in gt if w['word']==r['word'] and overlap(w,r)]
            if r['error']=='insertions' and any(p['speaker']==r['mapped_reference'] for p in matching):natural.add(i)
            if (r['error']=='insertions' and not any(w['speaker']==r['mapped_reference'] for w in matching)
                and any(tokens[k]['error']=='correct' and any(w['speaker']==tokens[k]['mapped_reference'] for w in matching)
                        for k in partners)):suspect.add(i)
        wt=[dict(**r,duplicate_partners=by_token.get(i,[]),supported_other_speaker_copy=i in suspect) for i,r in enumerate(tokens)]
        ledger=out/name/'error_tokens.jsonl';write_jsonl(ledger,wt)
        summary[name]=dict(official=dict(counts),official_assignment=assignment,duplicate_pairs=len(pairs),tokens_in_duplicate_pairs=len(by_token),
            insertions_in_duplicate_pairs=sum(tokens[i]['error']=='insertions' for i in by_token),
            duplicate_insertions_with_own_matching_reference=len(natural),reference_supported_other_speaker_copies=len(suspect),ledger=digest(ledger))
    waves={r['speaker']:sf.read(r['file'],dtype='float32')[0] for r in read(root/'complete.json')['streams']}
    targets={spk:out_id for out_id,spk in d['mapping'].items()}
    acoustic=[]
    for a,b,active in activity_segments(by_speaker(session['utterances']),session['uem']):
        if len(active)!=1 or b-a<.20:continue
        source=next(iter(active));track=targets.get(source)
        if track not in waves or len(waves)<2:continue
        e={k:float(np.mean(v[round(a*16000):round(b*16000)].astype(np.float64)**2)) for k,v in waves.items()}
        other=max(v for k,v in e.items() if k!=track)
        if e[track]<=0 or other<=0:continue
        acoustic.append(dict(start=a,end=b,duration=b-a,reference=source,track=track,other_minus_target_dB=10*np.log10(other/e[track])))
    frame=out/'solo_leakage.jsonl';write_jsonl(frame,acoustic)
    gain=[r['other_minus_target_dB'] for r in acoustic]
    leakage=dict(eligible_single_speaker_intervals=len(gain),seconds=sum(r['duration'] for r in acoustic),
                 median_strongest_other_minus_target_db=float(np.median(gain)) if gain else None,
                 other_equal_or_louder=sum(bool(v>=0) for v in gain),ledger=digest(frame))
    save(out/'error_audit.json',dict(session=sid,split=session['split'],crops=len(crop),scoring=digest(out/'summary.json'),
        source=digest(__file__),inputs={'annotation':digest(ann),'estimated_rttm':digest(out/'estimated.rttm')},models=summary,
        reference_speakers=len(per_speaker),estimated_speakers=len(waves),reference_words_by_speaker=dict(per_speaker),
        reference_words_without_mapped_enrollment=unenrolled,normalized_timed_reference_words=len(gt),crop_coverage=dict(cover),diarization_mapping=d['mapping'],
        solo_audio_leakage=leakage,scope='Formal inputs use estimated RTTM only. Ground truth enters post-hoc scoring, speaker matching, coverage and leakage diagnosis. Official edits are reproduced by time-constrained alignment under the selected permutation. Positive temporal intersection and equal normalized words across distinct outputs define duplicate candidates. Candidate tokens, word pairs and official insertion errors have different denominators. Cross-output energy uses the stored continuous floats before the author per-crop peak normalization. Unaligned clean acoustic targets are unavailable.'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--inference-root',default=ROOT,type=Path)
    main(parser.parse_args().inference_root)
