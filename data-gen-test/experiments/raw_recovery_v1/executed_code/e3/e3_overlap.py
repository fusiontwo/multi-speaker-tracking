"""Fixed and diagnostic spatial actions on synthetic overlap and absence controls."""
import shutil
from common import *
from spatial import delay_sum,measured_mvdr,gss_extract
from evaluate import cpwer,token_recall,vad_coverage,diar_metrics


def main():
    folder=OUT/'e3';folder.mkdir(exist_ok=True)
    snap=OUT/'executed_code/e3';snap.mkdir(parents=True,exist_ok=True)
    for name in ('common.py','spatial.py','prepare_overlap.py','e3_overlap.py','evaluate.py','diarize.py'):
        shutil.copy2(Path(__file__).parent/name,snap/name)
    sources=read(OUT/'synthetic/sources.json');scenes=read(OUT/'synthetic/scenes.json')
    calibrations={int(n):np.load(s['calibration']['path']) for n,s in sources.items()}
    model=ASR();dump(folder/'model.json',dict(signature(),load_seconds=model.load_seconds))
    for number,scene in enumerate(scenes):
        x=audio(scene['audio']);diar=read(OUT/'e3_diarization'/f"{scene['id']}.json")
        b=scene.get('b_output');actions=['mic01','fixed_front_das16','pred_gss16']
        if b is not None:actions+=['oracle_target_das16','oracle_target_mvdr16']
        for action in actions:
            dest=folder/f"{scene['id']}__{action}.json"
            if dest.exists():continue
            outputs=[];cost=0.
            if action=='mic01':outputs=[('single',x[:,0])]
            elif action=='fixed_front_das16':
                y,cost=delay_sum(x,calibrations[1]['delays']);outputs=[('single',y)]
            elif action=='oracle_target_das16':
                y,cost=delay_sum(x,calibrations[b]['delays']);outputs=[('known_target',y)]
            elif action=='oracle_target_mvdr16':
                y,cost=measured_mvdr(x,calibrations[b]['rtf']);outputs=[('known_target',y)]
            else:
                for sp in sorted({s['speaker'] for s in diar['segments']}):
                    y,c=gss_extract(x,diar['segments'],sp,0.,len(x)/SR,context=0.);cost+=c
                    outputs.append((sp,y))
            results=[]
            for stream,y in outputs:
                rec=model.transcribe(y);results.append(dict(stream=stream,**rec))
            hypotheses={r['stream']:r['text'] for r in results}
            reference={r['speaker']:r['text'] for r in scene['references']}
            cp=cpwer(reference,hypotheses)
            vad,vs=model.vad(x[:,0])
            target={}
            if b is not None:
                text=sources[str(b)]['text'];onset=scene['onset'];end=onset+sources[str(b)]['frames']/SR
                recalls=[];timed=[]
                for r in results:
                    recalls.append(token_recall(text,r['text']))
                    words=' '.join(w['word'] for w in r['words'] if onset-.3 <= (w['start']+w['end'])/2 <= end+.3)
                    timed.append(token_recall(text,words))
                recall=max(recalls,default=0.);timed_recall=max(timed,default=0.)
                target=dict(text=text,present=scene['condition'] in ('overlap','B_only'),
                            token_recall=recall,timed_token_recall=timed_recall,
                            lexical_recovered=bool(recall>=.8),timed_lexical_recovered=bool(timed_recall>=.8),
                            lexical_false_detection=bool(scene['condition']=='noise_control' and recall>=.8),
                            vad_union_coverage=vad_coverage(vad,onset,end),
                            note='Lexical evidence only; not proof of target identity. Mixture VAD cannot detect a hidden B independently of A.')
                if scene['condition']=='B_only':target['isolated_vad_miss']=target['vad_union_coverage']<.5
                if action.startswith('oracle_target'):
                    target['target_only_wer']=score(text if target['present'] else '',results[0]['text'])
            # Clip activity is deliberately coarse for this inventory screen; exact speech RTTM is scored separately in real data.
            activity=[dict(speaker=r['speaker'],start=r['start'],end=r['end']) for r in scene['references']]
            dm=diar_metrics(activity,diar['segments'],scene['duration'])
            result=dict(scene=scene['id'],condition=scene['condition'],a_output=scene.get('a_output'),b_output=b,
                        level_db=scene.get('level_db'),onset=scene.get('onset'),action=action,
                        oracle_known_target=action.startswith('oracle_target'),outputs=results,
                        enhancement_seconds=cost,asr_seconds=sum(r['seconds'] for r in results),
                        diarization_seconds=diar['seconds'] if action=='pred_gss16' else 0.,
                        vad_seconds=vs,cpwer=cp,target=target,diarization=dm,
                        identity_metric_scope='Synthetic clip-support inventory diagnostic, not fine speech-boundary DER')
            dump(dest,result)
        print('E3',number+1,len(scenes),scene['id'],flush=True)
    print('E3_COMPLETE',flush=True)


if __name__=='__main__':main()
