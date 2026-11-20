"""C2 actual pipeline errors, distinct from the controlled injection experiment."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from .common import dump, normalize, progress
from .language_experiment import TextModel, utterances
from .metrics import wer


def overlap(a, b):
    return max(0, min(a['end'],b['end'])-max(a['start'],b['start']))/max(max(a['end'],b['end'])-min(a['start'],b['start']),1e-12)


def localized_assignments(issues,truth):
    """One-to-one event matches, maximizing match count before temporal IoU."""
    from scipy.optimize import linear_sum_assignment
    if not issues or not truth:return {}
    weights=np.zeros((len(issues),len(truth)))
    for i,issue in enumerate(issues):
        a,b=issue.get('start'),issue.get('end')
        if not isinstance(a,(int,float)) or not isinstance(b,(int,float)) or not math.isfinite(a) or not math.isfinite(b) or b<=a:continue
        for j,event in enumerate(truth):
            if issue.get('type')!=event['type']:continue
            iou=overlap(issue,event)
            if iou>=.5:weights[i,j]=len(issues)+len(truth)+1+iou
    ii,jj=linear_sum_assignment(-weights)
    return {int(i):int(j) for i,j in zip(ii,jj) if weights[i,j]>0}


def run(args):
    out=Path(args.output)
    cases=[]
    for path in sorted(Path(args.fusion).glob('*/result.json')):
        result=json.loads(path.read_text());base=json.loads((path.parent/'base.json').read_text())
        cases.append((base,result))
    if not cases:raise RuntimeError('No completed common-task acoustic outputs')
    dump(out/'protocol.json',dict(cases=len(cases),conditions=['none','correct','shuffled','unrelated'],
        source='Unmodified common-window A baseline (raw-mono Whisper + ECAPA), no injected errors',
        context='Current observed transcript always visible; correct adds chronological neighboring observed turns, not reference text',
        missing_definition='At least three reference words and zero aligned lexical hits in the reference interval, pooling all predicted IDs',
        attribution_definition='At least two correctly recognized words in the time interval, but zero hits attributed to the reference speaker',
        truth_scope='Reference-alignment proxies for missing_utterance and swapped_speaker; other error types are unadjudicated here',
        acoustic_verification='Existing D spatial ASR/attribution outputs evaluated independently: WER<=0.2 and interval IoU>=0.5 with permutation-matched speaker',
        content='LLM proposals scored as proposals only; never treated as acoustically verified recovery'))
    model=TextModel();total=0
    for idx,(base,result) in enumerate(cases):
        case=base['case'];ref=case['ref'];words=base['words']['A'];turns=utterances(words)
        view=[{k:s[k] for k in ['start','end','speaker','text']} for s in turns]
        mapping=result['conditions']['A']['diarization_on_word_intervals']['mapping']
        truth=[]
        for i,s in enumerate(ref):
            if len(normalize(s['text']).split())<3:continue
            temporal=[w for w in words if s['start']<=(w['start']+w['end'])/2<=s['end']]
            content=wer(s['text'],' '.join(w['word'] for w in temporal))
            attributed=wer(s['text'],' '.join(w['word'] for w in temporal if mapping.get(w['speaker'])==s['speaker']))
            kind='missing_utterance' if content['hits']==0 else ('swapped_speaker' if content['hits']>=2 and attributed['hits']==0 else None)
            if kind:truth.append(dict(type=kind,reference_utterance_id=i,**{k:s[k] for k in ['start','end','speaker','text']}))
        # Adjacent-window context uses observed A transcripts only.
        meeting=case['id'].split('_mc_')[0]
        neighboring=[b for b,_ in cases if b['case']['id'].split('_mc_')[0]==meeting and b['case']['id']!=case['id']]
        correct=[]
        for b in neighboring:
            shift=b['case']['start']-case['start']
            for t in utterances(b['words']['A']):
                correct.append(dict(start=t['start']+shift,end=t['end']+shift,speaker=b['case']['id']+'/'+t['speaker'],text=t['text']))
        correct=sorted(correct,key=lambda s:min(abs(s['start']),abs(s['end']-20)))[:10]
        correct.sort(key=lambda s:s['start'])
        unrelated=next((b for b,_ in cases if b['case']['id'].split('_mc_')[0]!=meeting),None)
        for context in ['none','correct','shuffled','unrelated']:
            path=out/case['id']/(context+'.json')
            if path.exists():total+=1;continue
            ctx=[dict(s) for s in correct] if context!='none' else []
            if context=='shuffled':
                texts=[s['text'] for s in ctx];np.random.default_rng(20261116+idx).shuffle(texts)
                for s,text in zip(ctx,texts):s['text']=text
            if context=='unrelated':
                ctx=[] if unrelated is None else [dict(start=s['start'],end=s['end'],speaker=unrelated['case']['id']+'/'+s['speaker'],text=s['text']) for s in utterances(unrelated['words']['A'])[:10]]
            request=dict(task='Detect possible missing utterances or wrong speaker attribution in the target transcript. Other error types may be reported separately. No audio is available. Do not invent missing speech. Abstain or request acoustic reverification when uncertain.',
                target_transcript=view,context=ctx,context_speaker_scope='Context IDs are independent clip-local labels and cannot be identified with target IDs without acoustic evidence',allowed_speakers=sorted({w['speaker'] for w in words}),
                response_schema={'issues':[{'type':'missing_utterance or swapped_speaker or other','start':'seconds','end':'seconds','speaker':'existing ID or null','content':'proposal or null'}],
                                 'action':'abstain or acoustic_reverification or propose_correction'})
            response=model.generate(json.dumps(request),512);parsed=response.get('parsed')
            issues=parsed.get('issues') if isinstance(parsed,dict) else None
            valid=isinstance(issues,list);issues=issues if valid else []
            scored=[];unscored=[]
            for issue in issues:
                if not isinstance(issue,dict):unscored.append(issue);continue
                if issue.get('type') not in ['missing_utterance','swapped_speaker']:unscored.append(issue);continue
                scored.append(issue)
            assignment=localized_assignments(scored,truth)
            matched=set(assignment.values());details=[]
            for issue_index,issue in enumerate(scored):
                j=assignment.get(issue_index);correct_match=j is not None
                event=truth[j] if correct_match else None
                verification={}
                if event:
                    ri=event['reference_utterance_id']
                    verification={name:result['conditions'][name]['utterances'][ri]['success'] for name in ['S','A+S','A+S+L']}
                details.append(dict(issue=issue,matched_reference_event=j if correct_match else None,
                    proposed_speaker_correct=(mapping.get(issue['speaker'])==event['speaker']) if event and isinstance(issue.get('speaker'),str) else None,
                    proposed_content_wer=wer(event['text'],issue['content']) if event and isinstance(issue.get('content'),str) else None,
                    independent_acoustic_reverification_success=verification))
            dump(path,dict(case=case['id'],meeting=meeting,context=context,request=request,response=response,
                reference_proxy_events=truth,valid_response=valid,scored_issue_count=len(scored),unadjudicated_issues=unscored,
                localized_true_positives=len(matched),false_positives=len(scored)-len(matched),reference_events=len(truth),
                precision=len(matched)/len(scored) if scored else None,recall=len(matched)/len(truth) if truth else None,
                negative_control_false_positive=bool(scored) if not truth and valid else None,details=details,
                action=parsed.get('action') if isinstance(parsed,dict) else None))
            total+=1
        progress('C2_real',case=case['id'],event='done',reference_proxy_events=len(truth))
    if total!=len(cases)*4:raise RuntimeError('Incomplete C2 actual-error context grid')
    dump(out/'completion.json',dict(status='completed',cases=len(cases),expected=len(cases)*4,completed=total))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--fusion',required=True);p.add_argument('--output',required=True)
    run(p.parse_args())
