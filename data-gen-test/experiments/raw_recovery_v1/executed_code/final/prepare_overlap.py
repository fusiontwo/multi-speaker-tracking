"""Synthetic recorded-image mixtures, source-aligned GT and matched controls.

GT phrases are used only to construct/evaluate scenes. No GT enters a deployable method.
Short audience examples include greetings and follow-up clauses, not only questions.
"""
import re
import shutil
import time
import jiwer
from common import *
from spatial import calibration


PHRASES={
    3:["I have one follow-up", "That's my first question Matt", "Good morning"],
    4:["Hi good morning"],
    5:["Thanks so much for taking the question here", "Good morning"],
    6:["Thanks for sneaking me in here", "Hey guys"],
    7:["actually just two quick questions", "So you know great quarter", "Oh thanks guys"],
    8:["Is it at the ports", "Is it on the production side", "Good morning guys"],
    9:["And now you're going to the holiday season", "Good morning guys"],
    10:["good morning everybody"]}


def token_words(rec):
    tokens=[];times=[]
    for w in rec['words']:
        for token in normalize(w['word']).split():tokens.append(token);times.append((w['start'],w['end']))
    return tokens,times


def find_tokens(haystack,needle):
    return [i for i in range(len(haystack)-len(needle)+1) if haystack[i:i+len(needle)]==needle]


def choose_a(row,rec):
    """Word-boundary aligned ~8 s context; GT interior words retained, including ASR deletions."""
    r=normalize(row['text']).split();h,times=token_words(rec)
    alignment=jiwer.process_words(' '.join(r),' '.join(h));matches={}
    for chunk in alignment.alignments[0]:
        if chunk.type=='equal':
            for ri,hi in zip(range(chunk.ref_start_idx,chunk.ref_end_idx),range(chunk.hyp_start_idx,chunk.hyp_end_idx)):matches[ri]=hi
    starts=[i for i in sorted(matches) if times[matches[i]][0]>=5]
    for i in starts:
        a=times[matches[i]][0]-.12
        ends=[j for j in sorted(matches) if j>i and 8<=times[matches[j]][1]+.12-a<=9]
        if ends:
            j=ends[0];b=times[matches[j]][1]+.12
            return a,b,' '.join(r[i:j+1])
    raise ValueError('Cannot find source-aligned presenter context')


def choose_b(output,reference_rows):
    for phrase in PHRASES[output]:
        target=normalize(phrase).split()
        for row in reference_rows:
            if row['output_speaker_number']!=output:continue
            ref=normalize(row['text']).split()
            if not find_tokens(ref,target):continue
            rec=read(OUT/'e1'/f"{row['utterance_id']}_dry.json")['asr']
            h,t=token_words(rec)
            for pos in find_tokens(h,target):
                a=max(0,t[pos][0]-.12);b=t[pos+len(target)-1][1]+.12
                if .6<=b-a<=3 and b<=row['end']-row['start']-.05:
                    overlaps_other=False
                    for line in (RUN/'ground_truth/reference_recording_estimated.rttm').read_text().splitlines():
                        q=line.split();lo=float(q[3]);hi=lo+float(q[4])
                        if q[7]!=row['speaker'] and min(row['start']+b,hi)>max(row['start']+a,lo):
                            overlaps_other=True
                    if not overlaps_other:return row,a,b,' '.join(target),phrase
    raise ValueError(f'No fully matched short GT phrase for speaker {output}; inspect source transcription')


def write_scene(folder,scene_id,components,meta):
    x=sum(components)
    scale=min(1.,.9/max(float(np.max(np.abs(x))),1e-12))
    x=np.asarray(x*scale,dtype=np.float32)
    path=folder/f'{scene_id}.wav';sf.write(path,x,SR,subtype='FLOAT')
    saved=audio(path)
    assert saved.shape==x.shape and np.array_equal(saved,x)
    return dict(id=scene_id,audio=str(path.resolve()),duration=len(x)/SR,common_scale=scale,
                synthetic=True,channel_ids=list(range(1,17)),**meta)


def main():
    folder=OUT/'synthetic';folder.mkdir(exist_ok=True)
    if (folder/'scenes.json').exists():
        print('Synthetic manifest already exists; preserving it',flush=True);return
    ref=refs();sources={}
    for output in (1,2):
        row=next(r for r in ref if r['output_speaker_number']==output and r['clean_reference'])
        a,b,text=choose_a(row,read(OUT/'e1'/f"{row['utterance_id']}_dry.json")['asr'])
        sources[output]=dict(row=row,start=row['start']+a,end=row['start']+b,text=text,
                             source_start=a,source_end=b,kind='presenter_context')
    for output in range(3,11):
        row,a,b,text,phrase=choose_b(output,ref)
        sources[output]=dict(row=row,start=row['start']+a,end=row['start']+b,text=text,
                             source_start=a,source_end=b,kind='short_audience_phrase',original_phrase=phrase)
    bank=folder/'source_images';bank.mkdir(exist_ok=True)
    calibrations=folder/'calibration';calibrations.mkdir(exist_ok=True)
    for output,item in sources.items():
        x=audio(raw_path(),item['start'],item['end']);item['frames']=len(x)
        path=bank/f'speaker_{output:02d}.wav';sf.write(path,x,SR,subtype='FLOAT');item['audio']=str(path.resolve())
        # Calibration shares the room/speaker but never a test sample, including a 1 s guard.
        options=[]
        for row in ref:
            if row['output_speaker_number']!=output:continue
            for a in np.arange(row['start']+2,row['end']-7,1.):
                if a+5<=item['start']-1 or a>=item['end']+1:
                    y=audio(raw_path(),a,a+5);options.append((float(np.mean(y*y)),float(a),y))
        if not options:raise ValueError(f'No disjoint calibration for output {output}')
        _,a,y=max(options,key=lambda z:z[0]);cal=calibration(y)
        np.savez(calibrations/f'speaker_{output:02d}.npz',rtf=cal['rtf'],delays=cal['delays'])
        item['calibration']=dict(start=a,end=a+5,seconds=cal['seconds'],oracle_known_target=True,
                                 path=str((calibrations/f'speaker_{output:02d}.npz').resolve()))
    dump(folder/'sources.json',{str(k):v for k,v in sources.items()})
    room_duration=read(RUN/'completion_summary.json')['recorded_seconds']
    noise_start=room_duration-3.05;noise=audio(raw_path(),noise_start,noise_start+3.)
    # Confirm the noise control does not intersect mapped annotated speech.
    for line in (RUN/'ground_truth/reference_recording_estimated.rttm').read_text().splitlines():
        q=line.split();assert float(q[3])+float(q[4])<=noise_start
    scene_audio=folder/'audio';scene_audio.mkdir(exist_ok=True);scenes=[];mix_checks=[]
    for a_id in (1,2):
        A=audio(sources[a_id]['audio'])
        scenes.append(write_scene(scene_audio,f'control_A{a_id}',[A],dict(condition='A_only',a_output=a_id,b_output=None,
            references=[dict(speaker='A',start=0.,end=len(A)/SR,text=sources[a_id]['text'])])))
    for b_id in range(3,11):
        B=audio(sources[b_id]['audio'])
        # Same 8+ second context length, silence around isolated B, no per-mic gain changes.
        base=np.zeros((round(9*SR),16),np.float32);base[2*SR:2*SR+len(B)]=B
        scenes.append(write_scene(scene_audio,f'control_B{b_id}',[base],dict(condition='B_only',a_output=None,b_output=b_id,onset=2.,
            references=[dict(speaker='B',start=2.,end=2+len(B)/SR,text=sources[b_id]['text'])])))
    for a_id in (1,2):
        A=audio(sources[a_id]['audio'])
        for b_id in range(3,11):
            B=audio(sources[b_id]['audio'])
            for onset in (2.,5.):
                first=round(onset*SR);last=first+len(B)
                if last>len(A):raise ValueError('Target does not fit background context')
                for level in (-3,-9,-15):
                    # Array-average observed component energy, not a geometric clean-speech SIR.
                    alpha=10**(level/20)*np.sqrt(np.mean(A[first:last].astype(float)**2)/np.mean(B.astype(float)**2))
                    component=np.zeros_like(A);component[first:last]=B*alpha
                    meta=dict(condition='overlap',a_output=a_id,b_output=b_id,onset=onset,level_db=level,alpha=float(alpha),
                              component_level_definition='16-channel pooled RMS over target support, including recorded noise',
                              references=[dict(speaker='A',start=0.,end=len(A)/SR,text=sources[a_id]['text']),
                                          dict(speaker='B',start=onset,end=last/SR,text=sources[b_id]['text'])])
                    sid=f'A{a_id}_B{b_id}_L{abs(level):02d}_T{int(onset)}'
                    scenes.append(write_scene(scene_audio,sid,[A,component],meta))
                    achieved=20*np.log10(np.sqrt(np.mean(component[first:last].astype(float)**2)/np.mean(A[first:last].astype(float)**2)))
                    mix_checks.append(dict(id=sid,requested_db=level,achieved_db=float(achieved),shared_alpha=True))
                    # Matched additional ambient noise, same scalar and time support as B.
                    n=np.zeros_like(A);n[first:last]=noise[:len(B)]*alpha
                    scenes.append(write_scene(scene_audio,sid+'_noise',[A,n],dict(meta,condition='noise_control',
                        references=[meta['references'][0]],noise_source_start=noise_start)))
    assert all(abs(v['requested_db']-v['achieved_db'])<1e-4 for v in mix_checks)
    dump(folder/'scenes.json',scenes)
    dump(folder/'validity.json',dict(passed=True,overlap_scenes=len(mix_checks),total_scenes=len(scenes),
                                    check='Float32 roundtrip exact; all-channel scalar alpha and measured component ratios checked',
                                    actual_simultaneous_recording=False,noise_control_source=[noise_start,noise_start+3],
                                    noise_double_counting='Each recorded source includes room noise; matched extra-noise controls supplied, not assumed absent',
                                    calibration_test_sample_overlap=False,level_checks=mix_checks))
    print('SYNTHETIC_COMPLETE',len(scenes),[(k,round(v['end']-v['start'],2),v['text']) for k,v in sources.items()],flush=True)


if __name__=='__main__':main()
