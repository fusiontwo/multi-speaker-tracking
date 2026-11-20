"""Preserve natural meeting clocks. Microphone pseudo-stems are NOT clean sources."""
import collections
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import numpy as np
import soundfile as sf
R=Path(__file__).resolve().parents[1];B=R.parents[1]
sys.path.insert(0,str(B/'src'))
from motivation.icsi import DATA,read_meeting,decode

def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2))

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def prepare(mid,start,end,folder,make_pseudo=True):
    folder.mkdir(parents=True,exist_ok=True);m=read_meeting(mid);duration=end-start
    refs=[dict(s,start=max(start,s['start'])-start,end=min(end,s['end'])-start,
        original_start=s['start'],original_end=s['end'],boundary_clipped=s['start']<start or s['end']>end)
        for s in m['segments'] if s['end']>start and s['start']<end]
    speakers=sorted(set(s['speaker'] for s in refs));n=round(duration*16000)
    act=np.zeros((len(speakers),int(np.ceil(duration*100))),bool)
    for s in refs:act[speakers.index(s['speaker']),int(s['start']*100):int(np.ceil(s['end']*100))]=True
    for s in refs:
        a,b=int(s['start']*100),int(np.ceil(s['end']*100))
        s.update(source_dataset='ICSI',source_utterance_id=s['id'],scenario_type='natural',transcript=s['text'],
            overlapping_speakers=[sp for i,sp in enumerate(speakers) if sp!=s['speaker'] and act[i,a:b].any()],
            overlap_fraction=float(np.mean(act[:,a:b].sum(0)>1)),playback_device=None,playback_offset=None,estimated_clock_drift=None)
    channels=[ch for ch,v in m['channels'].items() if v.get('Mic')=='c2' and (DATA/'Signals'/mid/f'{ch}.sph').exists()]
    raw=[];input_hashes={}
    for ch in channels:
        y=decode(mid,ch,start,end)
        if len(y)!=n:raise RuntimeError((mid,ch,len(y),n))
        raw.append(y);p=DATA/'Signals'/mid/f'{ch}.sph';input_hashes[str(p)]=sha(p)
    audio=folder/'natural_farfield.wav';sf.write(audio,np.stack(raw,axis=1),16000,subtype='PCM_16')
    mapping=[]
    for i,sp in enumerate(speakers):
        ch=m['participants'][sp].get('Channel');pseudo=ch is None;ch=ch or channels[0]
        path=DATA/'Signals'/mid/f'{ch}.sph';input_hashes[str(path)]=sha(path)
        row=dict(speaker_id=sp,index=i,source_channel=ch,original_audio_path=str(path),has_personal_mic=not pseudo,
            source_quality='farfield annotation-gated pseudo-source' if pseudo else 'close-mic annotation-gated pseudo-source with leakage',
            clean_isolation=False,playback_device=None,nominal_angle=None,playback_offset=None,estimated_clock_drift=None)
        if make_pseudo:
            y=decode(mid,ch,start,end);y=np.pad(y,(0,max(0,n-len(y))))[:n];mask=np.zeros(n,np.float32)
            for s in refs:
                if s['speaker']!=sp:continue
                a=max(0,int(s['start']*16000));b=min(n,int(np.ceil(s['end']*16000)));mask[a:b]=1
            # Only 5ms inside-interval ramps; no removal of overlapped annotations.
            edges=np.diff(np.pad(mask,(1,1)))
            for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)):
                f=min(80,(b-a)//2)
                if f:mask[a:a+f]=np.linspace(0,1,f);mask[b-f:b]=np.linspace(1,0,f)
            y*=mask;out=folder/f'speaker_{i:02}.wav';sf.write(out,y,16000,subtype='PCM_16')
            row.update(audio=str(out),sha256=sha(out),peak=float(abs(y).max()),rms=float(np.sqrt(np.mean(y*y))))
        mapping.append(row)
    stats=[]
    for i,sp in enumerate(speakers):
        ss=[s for s in refs if s['speaker']==sp];gaps=[b['start']-a['end'] for a,b in zip(ss,ss[1:])]
        stats.append(dict(speaker=sp,turns=len(ss),speech_seconds=float(act[i].sum()/100),short_turns_le1s=sum(s['end']-s['start']<=1 for s in ss),
            first_start=min(s['start'] for s in ss),last_end=max(s['end'] for s in ss),max_return_gap_s=max(gaps,default=0)))
    metadata=dict(id=f'{mid}_{start}_{end}_longform',dataset='ICSI Meeting Corpus',source_url='https://groups.inf.ed.ac.uk/ami/icsi/',
        license='CC BY 4.0',meeting=mid,scenario_type='natural',duration_seconds=duration,source_start=start,source_end=end,
        source_sample_rate=16000,playback_sample_rate=48000,source_speaker_count=len(speakers),personal_mic_count=sum(r['has_personal_mic'] for r in mapping),
        valid_isolated_sources=False,level1_achieved=False,option='D: natural long-form meeting; optional contaminated pseudo-stems',
        conversation_continuity=True,reference_type='human MRT segment transcripts; no word-level reference in this loader',
        source_notes=m['notes'],transcript_sha256=m['transcript_sha256'],input_hashes=input_hashes,
        natural_audio=str(audio),audio_sha256=sha(audio),channels=channels,utterances=len(refs),speaker_statistics=stats,
        activity_count_seconds={str(k):float(np.sum(act.sum(0)==k)/100) for k in range(len(speakers)+1)},
        limitations=['Headset channels include leakage and room response.','Two missing Buw001 headset streams cannot be reconstructed as clean ground truth.',
                    'Pseudo-stems use reference activity and are not a deployable separation output.','Boundary-clipped reference words are not exactly timed; scorer must identify this limitation.'])
    dump(folder/'conversation_metadata.json',metadata);dump(folder/'speaker_mapping.json',mapping)
    dump(folder/'conversation_transcript.json',refs);dump(folder/'utterance_timeline.json',refs)
    scene=dict(id=metadata['id'],audio=str(audio),duration=duration,speaker_count=len(speakers),segments=refs,
        diar_reference=refs,boundary_segments=[s for s in refs if s['boundary_clipped']],level='real_public_meeting',scenario_type='natural')
    dump(folder/'scene.json',scene);print(mid,duration,len(speakers),len(refs),flush=True)
    return scene

def main():
    with zipfile.ZipFile(DATA/'annotations/ICSI_original_transcripts.zip') as z:
        ids=sorted(Path(n).stem for n in z.namelist() if n.endswith('.mrt'))
    inventory=[]
    for mid in ids:
        m=read_meeting(mid);sp=sorted(set(s['speaker'] for s in m['segments']));chs=[m['participants'][s].get('Channel') for s in sp]
        inventory.append(dict(meeting=mid,active_speakers=len(sp),personal_channels=len([x for x in chs if x]),unique_personal_channels=len(set(chs)-{None}),
            duration=max((s['end'] for s in m['segments']),default=0),participants=m['participants'],notes=m['notes']))
    dump(R/'results/audit/icsi_inventory.json',inventory)
    main_scene=prepare('Buw001',2008,4108,B/'datasets/longform_10speaker')
    fallback=prepare('Bmr001',0,2180,R/'data/fallback_3speaker')
    dump(R/'data/natural_scenes.json',[main_scene]);dump(R/'data/fallback_scene.json',fallback)

if __name__=='__main__':main()
