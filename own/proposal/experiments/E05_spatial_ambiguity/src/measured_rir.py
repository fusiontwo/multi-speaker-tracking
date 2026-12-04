"""Vary identity, chair, distance and reverberation with physically measured MIRD responses."""
import importlib.util
from scipy.signal import fftconvolve, resample_poly
import soundfile as sf
from study import *
from common.data_adapters.audio_features import Array, circular, distance

base=ROOT.parent/'baseline';art=base/'.artifacts';dst=out(5)/'mird';dst.mkdir(exist_ok=True)
spec=importlib.util.spec_from_file_location('mird_archive',base/'recipes/spatex_mird_20261201.py')
archive=importlib.util.module_from_spec(spec);spec.loader.exec_module(archive)
mapping=json.loads((art/'outputs/spatex-mird-20261201/convention.json').read_text())['mapping']
assert mapping['sign']==-1
engine=Array(np.column_stack([mapping['mic_x_m'],np.zeros(8)]),np.arange(181))
files=archive.mat_files()
speakers={}
for f in (art/'data/libri-verified/LibriSpeech/test-clean').glob('*/*/*.flac'):
    speakers.setdefault(f.parents[1].name,[]).append(f)
# Determine all source assignments using only file identities and lengths. Use different
# utterances for enrollment and test and the same source waveforms in every scene.
waves={};paths=[]
for voice in sorted(speakers,key=lambda s:keyhash(SEED,'MIRD',s)):
    clips=[]
    for f in sorted(speakers[voice],key=lambda s:keyhash(SEED,s.stem)):
        info=sf.info(f)
        if info.frames<32000:continue
        with sf.SoundFile(f) as audio:
            assert audio.samplerate==16000 and audio.channels==1
            audio.seek((len(audio)-32000)//2);x=audio.read(32000,dtype='float32')
        clips.append(x);paths.append(dict(source_speaker=voice,recording=f.stem,path=str(f),phase='test' if len(clips)==4 else 'enroll',start_sample=(info.frames-32000)//2,samples=32000))
        if len(clips)==4:break
    if len(clips)==4:waves[voice]=clips
    else:paths=[r for r in paths if r['source_speaker']!=voice]
    if len(waves)==16:break
assert len(waves)==16
csv(pd.DataFrame(paths),dst/'dry_sources.csv')
people=list(waves);angles=[0,15,30,60]
for rt in archive.RTS:
    for metres in [1,2]:
        outpath=dst/f'rt{rt}_{metres}m.csv'
        if outpath.exists():continue
        estimates={}
        for a in angles:
            p=files[rt,metres,a]
            h,_=archive.load_rir(p)
            # Keep measured direct path and 1.0 s of the real late response.
            direct=np.min(np.argmax(np.abs(h),axis=1))
            first=max(0,int(direct)-96)
            hs=resample_poly(h[:,first:first+48000].T,1,3,axis=0).astype('float32')
            for person in people:
                doa=[]
                for x in waves[person]:
                    mult=fftconvolve(x[:,None],hs,axes=0)[:len(x)]
                    doa.append(engine(mult))
                estimates[person,a]=doa
        rows=[]
        for i in range(0,len(people),2):
            pair=people[i:i+2]
            for gap in angles[1:]:
                registered=[0,gap]
                centers=[circular(estimates[p,a][:3]) for p,a in zip(pair,registered)]
                for j,person in enumerate(pair):
                    for swap in [False,True]:
                        true=registered[1-j if swap else j];observed=estimates[person,true][-1]
                        scores=distance(np.array(centers),observed);pred=pair[int(np.argmin(scores))]
                        # MIRD records angles from broadside. Our x-axis plane-wave convention
                        # makes a positive MIRD angle 90+a degrees in the front half-plane.
                        rows.append(dict(pair=i//2,person=person,separation=gap,distance_m=metres,rt60_label_s=float(rt),swapped=swap,
                                         actual_seat_deg=90+true,estimated_deg=observed,angle_error_deg=distance(observed,90+true),
                                         enrollment_doa_deg=json.dumps(centers),predicted=pred,identity_error=pred!=person))
        csv(pd.DataFrame(rows),outpath)
        print(rt,metres,len(rows),flush=True)
tab=pd.concat([pd.read_csv(p) for p in sorted(dst.glob('rt*.csv'))])
csv(tab,out(5)/'measured_rir_decisions.csv')
res=[]
for (rt,gap,sw),g in tab.groupby(['rt60_label_s','separation','swapped']):
    # The same eight dry speaker-pairs cross every room condition. Resample those
    # independent source-pairs; the one physical room has no between-room CI.
    tmp=g.assign(meeting_id=g.pair)
    a,lo,hi=cluster(tmp,tmp.identity_error,np.ones(len(tmp)))
    res.append(dict(rt60_label_s=rt,separation=gap,swapped=sw,n=len(g),dry_speaker_pairs=g.pair.nunique(),sae=a,low=lo,high=hi,
                    mean_doa_error_deg=g.angle_error_deg.mean(),median_doa_error_deg=g.angle_error_deg.median(),correct_doa_within5_but_wrong_id=((g.angle_error_deg<=5)&g.identity_error).sum()))
csv(pd.DataFrame(res),out(5)/'measured_rir_summary.csv')
dump(dict(independent_dry_speakers=16,source_pairs=8,clean_files_per_speaker=4,source_seconds=2,measured_spacings_m=[.08]*7,measured_response_rates_hz=[48000,16000],
          room_rt60_labels_s=[.16,.36,.61],source_distances_m=[1,2],source_separations_deg=[15,30,60],predefined_temporal_swap='independent target appears after silence at other registered chair',
          evidence='Synthetic speaker scenes rendered using physically measured eight-channel room responses. This is not a moving-person recording.'),
     out(5)/'measured_rir_config.json')
