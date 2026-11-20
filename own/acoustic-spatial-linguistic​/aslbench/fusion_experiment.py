"""Eight explicit A/S/L access conditions on exactly the same windows."""
import argparse
import copy
import gc
import itertools
import json
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.spatial.distance import pdist
import torch
from .common import SR,dump,normalize,progress
from .models import AcousticModels
from .language_experiment import TextModel,utterances
from .diar_experiment import cp_scores
from .metrics import diarization,wer

def acoustic_labels(models,transcripts,audios):
    vectors=[];segments=[];t=time.perf_counter()
    for channel,(tr,x) in enumerate(zip(transcripts,audios)):
        for seg in tr['segments']:
            a=max(0,round(seg['start']*SR));b=min(len(x),round(seg['end']*SR),a+4*SR)
            if b-a<.2*SR:continue
            vectors.append(models.embed(x[a:b]));segments.append(dict(seg,channel=channel))
    labels=fcluster(linkage(pdist(np.stack(vectors),metric='cosine'),method='average'),.65,criterion='distance') if len(vectors)>1 else np.zeros(len(vectors),int)
    for s,l in zip(segments,labels):s['speaker']=f'spk_{int(l)}'
    words=[]
    for channel,tr in enumerate(transcripts):
        candidates=[s for s in segments if s['channel']==channel]
        for w in tr['words']:
            label=max(candidates,key=lambda s:max(0,min(w['end'],s['end'])-max(w['start'],s['start'])))['speaker'] if candidates else 'unassigned'
            words.append(dict(w,speaker=label))
    return sorted(words,key=lambda w:w['start']),time.perf_counter()-t

def attribution_score(ref,words,duration):
    pred=[dict(start=w['start'],end=w['end'],speaker=w['speaker']) for w in words]
    dm=diarization(ref,pred,duration);mapping=dm['mapping'];assigned={i:[] for i in range(len(ref))}
    for w in words:
        spk=mapping.get(w['speaker']);mid=(w['start']+w['end'])/2
        candidates=[i for i,s in enumerate(ref) if s['speaker']==spk and s['start']<=mid<=s['end']]
        if candidates:
            i=max(candidates,key=lambda i:max(0,min(w['end'],ref[i]['end'])-max(w['start'],ref[i]['start'])))
            assigned[i].append(w)
    per=[]
    for i,s in enumerate(ref):
        ww=assigned[i];e=wer(s['text'],' '.join(w['word'] for w in ww))
        if ww:
            a=min(w['start'] for w in ww);b=max(w['end'] for w in ww)
            iou=max(0,min(b,s['end'])-max(a,s['start']))/max(max(b,s['end'])-min(a,s['start']),1e-12)
        else:iou=0.
        # Missing content is distinct from failed attribution: inspect all
        # hypothesis speakers in this time interval before labeling an omission.
        temporal=[w for w in words if s['start']<=(w['start']+w['end'])/2<=s['end']]
        content=wer(s['text'],' '.join(w['word'] for w in temporal))
        per.append(dict(id=i,speaker=s['speaker'],time_iou=iou,**e,
                        content_missing=bool(e['n_words']>0 and content['hits']==0),
                        attributed_word_count=len(ww),
                        success=bool(e['wer'] is not None and e['wer']<=.2 and iou>=.5)))
    return dict(diarization_on_word_intervals=dm,utterances=per)

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True);cases=[]
    for p in sorted(Path(args.audio_cases).glob('*/T1_raw_mono.json')):
        r=json.loads(p.read_text());cases.append((p.parent,r['case']))
    if not cases:raise RuntimeError('No paired C3 windows available')
    dump(out/'protocol.json',dict(n_cases=len(cases),conditions=['None','A','S','L','A+S','A+L','S+L','A+S+L'],
         common_task='speaker-attributed ASR over identical 20-second windows',
         A='ECAPA + fixed AHC, across all current output streams',S='estimated Conformer masks + MVDR, 3 streams',
         L='Qwen2.5-3B speaker-only correction; ASR text/timestamps frozen',
         None_condition='Whisper raw-mono ASR and one anonymous speaker; ASR learned linguistic priors are common to all conditions',
         limitations=['Pipelines have different capacity/compute; not a pure causal information-effect estimate.',
                     'S-only stream IDs are spatial output tracks, not guaranteed global identities.',
                     'No confidence-aware router fitted to evaluation outcomes. Oracle selection is only an upper bound.'],
         utterance_success='permutation-matched speaker, WER <= 0.2 and interval IoU >= 0.5',
         missing_content_definition='No exact reference/hypothesis word hits inside the reference utterance time interval, pooling all predicted speakers; lexical omission proxy, not a listening audit',
         primary='cpWER and tcpWER',worst_speaker_minimum_reference_words=50))
    models=AcousticModels(asr=True,embedding=True)
    for folder,c in cases:
        dest=out/c['id'];p=dest/'base.json'
        if p.exists():continue
        raw,_=sf.read(folder/'raw.wav',dtype='float32');tracks=[sf.read(folder/f'separated_{i}.wav',dtype='float32')[0] for i in range(3)]
        rt=models.transcribe(raw);st=[models.transcribe(x) for x in tracks]
        a,acost=acoustic_labels(models,[rt],[raw]);s_a,sacost=acoustic_labels(models,st,tracks)
        none=[dict(w,speaker='anonymous') for w in rt['words']]
        spatial=sorted([dict(w,speaker=f'stream_{i}') for i,tr in enumerate(st) for w in tr['words']],key=lambda w:w['start'])
        scost=json.loads((folder/'spatial.json').read_text())['seconds']
        costs={'None':rt['seconds'],'A':rt['seconds']+acost,'S':sum(t['seconds'] for t in st)+scost,
               'A+S':sum(t['seconds'] for t in st)+scost+sacost}
        dump(p,dict(case=c,words={'None':none,'A':a,'S':spatial,'A+S':s_a},costs=costs,
                    source_asr={'raw':rt,'separated':st}))
    del models;gc.collect();torch.cuda.empty_cache();model=TextModel();summaries=[]
    for folder,c in cases:
        dest=out/c['id'];base=json.loads((dest/'base.json').read_text());conditions=copy.deepcopy(base['words']);costs=base['costs'].copy()
        for base_name in ['None','A','S','A+S']:
            name='L' if base_name=='None' else base_name+'+L';path=dest/f'{name}.json'
            if path.exists():r=json.loads(path.read_text());conditions[name]=r['words'];costs[name]=r['seconds'];continue
            words=copy.deepcopy(conditions[base_name]);utts=utterances(words)
            request=dict(task='Assign or correct speaker labels only. Text and timestamps are immutable. Use consistent IDs within this meeting clip. Abstain if evidence is insufficient.',
                utterances=[dict(id=i,start=s['start'],end=s['end'],text=s['text'],speaker=s['speaker']) for i,s in enumerate(utts)],
                response_schema={'speaker_map':[{'id':'utterance integer ID','speaker':'ID string'}],'abstain':'boolean'})
            response=model.generate(json.dumps(request),512);parsed=response['parsed']
            if isinstance(parsed,dict) and parsed.get('abstain') is False:
                seen=set()
                for item in parsed.get('speaker_map',[]):
                    if not isinstance(item,dict):continue
                    i=item.get('id');speaker=item.get('speaker')
                    if isinstance(i,int) and 0<=i<len(utts) and i not in seen and isinstance(speaker,str) and 0<len(speaker)<50:
                        for wi in utts[i]['word_indices']:words[wi]['speaker']=speaker
                        seen.add(i)
            conditions[name]=words;costs[name]=costs[base_name]+response['seconds']
            dump(path,dict(words=words,request=request,response=response,seconds=costs[name]))
        result={};r=dict(id=c['id'],segments=c['ref']);duration=c['end']-c['start']
        for name,words in conditions.items():
            result[name]=dict(**cp_scores(r,words),**attribution_score(c['ref'],words,duration),seconds=costs[name])
        baseline=result['None']['utterances']
        for name,res in result.items():
            before=[u['success'] for u in baseline];after=[u['success'] for u in res['utterances']]
            failed=sum(not b for b in before);correct=sum(before)
            missing=[u['content_missing'] for u in baseline]
            res.update(conditional_recovery=sum(not b and a for b,a in zip(before,after))/failed if failed else None,
                       missing_utterance_recovery_recall=sum(m and a for m,a in zip(missing,after))/sum(missing) if any(missing) else None,
                       baseline_content_missing_utterances=sum(missing),
                       damage_rate=sum(b and not a for b,a in zip(before,after))/correct if correct else None,
                       recovered_utterance_ids=[i for i,(b,a) in enumerate(zip(before,after)) if not b and a],
                       damaged_utterance_ids=[i for i,(b,a) in enumerate(zip(before,after)) if b and not a])
        oracle=sum(any(res['utterances'][i]['success'] for res in result.values()) for i in range(len(baseline)))
        pairs=[]
        for first,second in itertools.permutations(result,2):
            left={u['id'] for u in result[first]['utterances'] if not u['success']}
            right={u['id'] for u in result[second]['utterances'] if not u['success']}
            pairs.append(dict(baseline=first,alternative=second,baseline_errors=sorted(left),alternative_errors=sorted(right),
                shared_errors=sorted(left&right),error_jaccard=len(left&right)/len(left|right) if left|right else None,
                conditional_recovery=len(left-right)/len(left) if left else None,
                damage_rate=len(right-left)/(len(baseline)-len(left)) if len(baseline)>len(left) else None))
        summary=dict(case=c['id'],meeting=c['id'].split('_mc_')[0],conditions=result,
                     oracle_selective_successes=oracle,n_reference_utterances=len(baseline),pairwise_recovery=pairs)
        dump(dest/'result.json',summary);summaries.append(summary)
        progress('D',case=c['id'],event='done',oracle_successes=oracle)
    complete=len(summaries)==len(cases) and all(len(s['conditions'])==8 for s in summaries)
    if not complete:raise RuntimeError('Incomplete eight-condition fusion evaluation')
    dump(out/'summary.json',dict(cases=summaries,n_cases=len(summaries),all_eight_conditions=complete,status='completed'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--audio-cases',required=True);p.add_argument('--output',required=True)
    run(p.parse_args())
