"""All-16 strong predicted-activity baseline, and explicitly oracle-timed diagnostics."""
import argparse
import shutil
import time
from common import *
from spatial import calibration,delay_sum,gss_extract


def activity_reference():
    result=[]
    for line in (RUN/"ground_truth/reference_recording_estimated.rttm").read_text().splitlines():
        p=line.split();start=float(p[3]);result.append(dict(start=start,end=start+float(p[4]),speaker=p[7]))
    return result


def enhance(x,segments,speaker,start,end):
    pieces=[];cost=0.
    for a in np.arange(start,end,20.):
        b=min(a+20.,end)
        y,s=gss_extract(x,segments,speaker,float(a),float(b));pieces.append(y);cost+=s
    return np.concatenate(pieces),cost


def merged_segments(segments):
    result=[]
    for sp in sorted({s['speaker'] for s in segments}):
        current=None
        for s in sorted([s for s in segments if s['speaker']==sp],key=lambda s:s['start']):
            if current is not None and s['start']-current['end']<=.3:
                current['end']=max(current['end'],s['end'])
            else:
                current=dict(s);result.append(current)
    return sorted(result,key=lambda s:s['start'])


def main():
    np.random.seed(20261111)
    folder=OUT/"e2";folder.mkdir(exist_ok=True)
    snap=OUT/"executed_code/e2";snap.mkdir(parents=True,exist_ok=True)
    for name in ('common.py','spatial.py','e2_spatial.py','diarize.py'):
        shutil.copy2(Path(__file__).parent/name,snap/name)
    x=audio(raw_path());model=ASR();dump(folder/"model.json",dict(signature(),load_seconds=model.load_seconds))
    ground=activity_reference()
    # Oracle segmentation and target activity: useful upper bound, never deployment score.
    for row in refs():
        for action in ('gt_das16','gt_gss16'):
            dest=folder/f"{row['utterance_id']}_{action}.json"
            if dest.exists():continue
            a,b=row['start'],row['end'];clip=x[round(a*SR):round(b*SR)]
            if action=='gt_das16':
                cal=calibration(clip[round(.5*SR):round(min(6.,len(clip)/SR-.5)*SR)])
                y,cost=delay_sum(clip,cal['delays']);cost+=cal['seconds']
            else:y,cost=enhance(x,ground,row['speaker'],a,b)
            rec=model.transcribe(y)
            dump(dest,dict(utterance_id=row['utterance_id'],output=row['output_speaker_number'],role=row['role'],
                           clean_reference=row['clean_reference'],action=action,oracle_timing=True,
                           oracle_activity=action=='gt_gss16',duration=len(y)/SR,asr=rec,
                           enhancement_seconds=cost,metrics=score(row['text'],rec['text'])))
            print('E2',row['utterance_id'],action,round(score(row['text'],rec['text'])['wer'],3),flush=True)
    # GT-free front end: continuous predicted diarization determines every ASR segment and target.
    diar=read(OUT/'diarization/full.json');pred=diar['segments'];segments=merged_segments(pred)
    dump(folder/'predicted_segments.json',segments)
    for action in ('pred_raw','pred_gss16'):
        results=[]
        for i,s in enumerate(segments):
            dest=folder/f"{action}_{i:04d}.json"
            if dest.exists():result=read(dest)
            else:
                a=max(0,s['start']);b=min(len(x)/SR,s['end'])
                if b<=a:continue
                if action=='pred_raw':y=x[round(a*SR):round(b*SR),0];cost=0.
                else:y,cost=enhance(x,pred,s['speaker'],a,b)
                rec=model.transcribe(y)
                for word in rec['words']:word.update(start=word['start']+a,end=word['end']+a,speaker=s['speaker'])
                result=dict(index=i,action=action,oracle=False,segment=s,asr=rec,enhancement_seconds=cost)
                dump(dest,result)
                print('E2_PRED',action,i+1,len(segments),flush=True)
            results.append(result)
        dump(folder/f'{action}_full.json',dict(action=action,oracle=False,diarization=diar,
                                              words=[w for r in results for w in r['asr']['words']],
                                              seconds=diar['seconds']+sum(r['asr']['seconds']+r['enhancement_seconds'] for r in results)))
    print('E2_COMPLETE',flush=True)


if __name__=='__main__':main()
