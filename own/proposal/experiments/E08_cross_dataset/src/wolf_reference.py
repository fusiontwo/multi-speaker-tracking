"""Audit the official 8-headset WOLF minute against the original audio clocks."""
import hashlib, tarfile
from scipy.ndimage import binary_closing, binary_opening
from scipy.signal import butter, sosfilt
import soundfile as sf
from study import *

dst=out(8)/'wolf_manual';dst.mkdir(exist_ok=True)
archive=Path.home()/'Downloads/Annotation.tar.gz'
rig=ROOT.parents[1]/'wolf-dataset/wolf_6/audio'
speech=[]
with tarfile.open(archive) as f:
    for p in f:
        if not p.name.endswith('.mlf'):continue
        who=Path(p.name).stem.split('_')[-1]
        for line in f.extractfile(p).read().decode().splitlines():
            if line.endswith(' speech'):
                a,b,_=line.split()
                speech.append(dict(alias=who,a=int(a)/1e7,b=int(b)/1e7))
people=sorted({r['alias'] for r in speech})
assert len(people)==8
# MLF raw coordinates give a minute ending at 320 s; the documentation instead
# describes 340–400 s. Evaluate both against headset waveforms, with no array,
# ECAPA prediction or transcript used to disambiguate the annotation clock.
hp=butter(2,80,'highpass',fs=48000,output='sos')
def energy(p):
    pieces=[];state=np.zeros((len(hp),2));need=400*48000
    with sf.SoundFile(p) as f:
        assert f.samplerate==48000 and f.channels==1 and len(f)>=need
        while need:
            block=f.read(min(need,48000*10),dtype='float32');y,state=sosfilt(hp,block,zi=state)
            pieces.append(10*np.log10((y.reshape(-1,480)**2).mean(axis=1)+1e-12));need-=len(block)
    return np.concatenate(pieces)
e=np.array([energy(rig/f'wolf_6_{p}.wav') for p in people])
prior=e[:,:26000]
scaled=e-np.percentile(prior,97,axis=1,keepdims=True)
# Energy dominance is relative to the loudest OTHER headset; functional calibration
# uses only pre-minute frames. References also reject a dominant moderator.
mod=energy(rig/'wolf_6_radiomic.wav');mod-=np.percentile(mod[:26000],97)
margins=np.stack([scaled[i]-np.maximum(np.delete(scaled,i,axis=0).max(axis=0),mod) for i in range(len(people))])
t=np.arange(e.shape[1])/100+.005
reference=[]
for offset in [0,80]:
    valid=(t>=260+offset)&(t<320+offset)
    for ix,p in enumerate(people):
        y=np.zeros(len(t),bool)
        for r in speech:
            if r['alias']==p:y|=(t>=r['a']+offset)&(t<r['b']+offset)
        auc,ap=rank_metrics(y[valid],margins[ix,valid]);reference.append(dict(offset_seconds=offset,alias=p,half=ix%2,auroc=auc,auprc=ap,speech_frames=y[valid].sum(),frame_count=valid.sum()))
clock=pd.DataFrame(reference);csv(clock,dst/'clock_comparison.csv')
avg=clock.groupby(['half','offset_seconds']).auroc.mean().unstack()
w=int(avg.loc[0].idxmax());other=80-w
passed=bool(avg.loc[0,w]>=.70 and avg.loc[0,w]-avg.loc[0,other]>=.10 and avg.loc[1,w]>=.70 and avg.loc[1,w]-avg.loc[1,other]>=.10)
dump(dict(source=str(archive),sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),speech_segments=len(speech),raw_earliest=min(r['a'] for r in speech),raw_latest=max(r['b'] for r in speech),official_documentation='WolfDataDocumentation.pdf, reference segmentations 5:40 to 6:40',tested_offsets_s=[0,80],selected_offset_s=w,alignment_supported=passed,independent_headsets=people[1::2],indirect_check='mean AUROC >=0.70 and advantage >=0.10 on even and odd headset indices for the clock preferred on even indices'),dst/'clock.json')
ordered=sorted(speech,key=lambda r:r['a']);refs=[];test=[]
for row in ordered:
    if any(r is not row and r['a']<row['b'] and r['b']>row['a'] for r in ordered):continue
    test.append(dict(id=keyhash('wolf manual',row['a'],row['b'])[:14],source_alias=row['alias'],start=row['a']+w,end=row['b']+w))
# Trace every retained or excluded source segment including cases with real annotated overlap.
csv(pd.DataFrame(ordered),dst/'official_speech_intervals.csv')
strict={p:sum(r['source_alias']==p for r in test) for p in people}
codes={x:chr(65+i) for i,x in enumerate(sorted(people,key=lambda p:keyhash(SEED,'wolf_6',p)))}
for idx,p in enumerate(people):
    # Independent headset pseudo-enrollment only. No manual test interval can enter.
    active=(prior[idx]>np.percentile(prior[idx],10)+20)&(margins[idx,:26000]>3)
    act=binary_opening(binary_closing(active,np.ones(31)),np.ones(21))
    edges=np.diff(np.r_[0,act.astype(int),0]);spans=list(zip(np.where(edges==1)[0]/100,np.where(edges==-1)[0]/100))
    for j,(a,b) in enumerate(spans[:3]):
        refs.append(dict(id=keyhash('wolf prior',a,b,p)[:14],speaker=codes[p],start=a,end=b))
    for r in test:
        if r['source_alias']==p:r['speaker']=codes[p]
csv(pd.DataFrame(test),dst/'manual_scoring_only.csv');csv(pd.DataFrame(refs),dst/'enrollment.csv')
csv(pd.DataFrame(test).drop(columns=['source_alias','speaker']),dst/'evaluation_blind.csv')
dump(dict(raw_sources=people,controlled_three_prior_manual_coverage=0 if min(strict.values())<3 else None,
          clean_manual_counts=strict,weak_enrollment_counts={p:sum(r['speaker']==codes[p] for r in refs) for p in people},
          evaluation_segments=len(test),doc_array='8 numbered table microphones; no verified coordinates',corpus_url='https://www.idiap.ch/en/dataset/wolf',
          published_description='https://publications.idiap.ch/index.php/publications/show/1914',
          scope='Scoring target is a single manually annotated PLAYER across the eight official headset tracks. Moderator activity is not manually annotated. No lexical transcript supplied.'),
     dst/'cohort.json')
