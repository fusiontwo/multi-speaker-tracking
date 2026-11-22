"""Build original Kaldi speaker enrollment and FBANK on aligned NOTSOFAR source images."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import soundfile as sf

from baselines.mca_dcf_ds.adaptation_session_features import native_fbank
from evaluation.io import digest, write_jsonl
from scripts.serial_experiments import save


DATA=Path('data_external/mca_joint_context/receipt.json')
ROOT=Path('results/metrics/mca_joint_original_crops')
CFG=Path('configs/mca_joint_original_crops.json')
SR=16000


def read(p):
    return json.loads(Path(p).read_text())


def pcm16(w):
    pcm=np.rint(w.astype(np.float64)*32768)
    if np.max(pcm)>32767 or np.min(pcm)<-32768 or not np.isfinite(pcm).all():
        raise ValueError('Native conversion requires clipping')
    restored=pcm.astype(np.float32)/32768
    return restored,float(np.abs(restored-w).max())


def intervals(active):
    edges=np.diff(np.r_[0,active.astype(np.int8),0])
    return list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1),strict=True))


def prepare(r,d):
    meta=read(r['metadata'])['columns']
    if digest(r['metadata'])!=r['metadata_sha256'] or digest(r['arrays'])!=r['arrays_sha256']:
        raise ValueError('Source hash mismatch')
    with np.load(r['arrays']) as z:
        raw=z['mixture'][:,0].astype(np.float32)/float(meta['mixture_scale']['values'])
        early=z['gt_spk_direct_early_echoes'][:,0].T.astype(np.float32)/float(meta['gt_spk_direct_early_echoes_scale']['values'])
        activity=z['gt_spk_activity_scores'].T.copy()
    if early.shape!=(3,204800) or activity.shape!=early.shape or not np.isin(activity,[-1,0,1]).all():raise ValueError('Missing true source rows')
    pcm,err=pcm16(raw)
    enrolled,enrerr=pcm16(early.reshape(-1))
    segments=[];active_slots=[]
    for slot,track in enumerate(activity):
        if not np.any(track>0):continue
        spans=[(a,b) for a,b in intervals(track>0) if b-a>=3200]
        if not spans:
            return dict(status='excluded',reason='Active source has no 200 ms confirmed enrollment span',slot=slot)
        active_slots.append(slot)
        offset=slot*len(track)
        segments += [dict(speaker=str(slot),start=(offset+a)/SR,end=(offset+b)/SR) for a,b in spans]
    if not segments:return dict(status='excluded',reason='No source active')
    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='joint_original_fbank_') as temp:
        t=Path(temp)
        p=t/'enrollment.wav';sf.write(p,enrolled,SR,subtype='PCM_16')
        manifest=t/'manifest.jsonl'
        sid=r['source']+'_'+str(r['start_sample']);tag='gt_direct_early'
        write_jsonl(manifest,[dict(dataset='notsofar_sim',session=sid,recordings=[dict(recording=tag,sample_rate=SR,
                    channels=1,duration=len(enrolled)/SR,audio_paths=[str(p)])])])
        prior=t/'prior.json';save(prior,dict(dataset='notsofar_sim',session=sid,recording=tag,conditioning='oracle',
             provenance='Source-isolated original direct-plus-early waveform, genuine ternary >0 enrollment spans',segments=segments))
        cmd=[sys.executable,'-m','baselines.mca_dcf_ds.kaldi_features','--manifest',str(manifest),'--dataset','notsofar_sim',
             '--session',sid,'--recording',tag,'--prior',str(prior),'--output',str(t/'native'),'--fbank-frame-shift-ms','10']
        with (d/'kaldi_enrollment.log').open('w') as f:
            subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        speakers=read(t/'native/metadata.json')['speakers'];commands=[]
        if list(map(int,speakers))!=active_slots:raise ValueError('Changed enrollment identity order')
        with np.load(t/'native/features.npz') as z:iv=z['ivectors'].copy()
        (t/'mix').mkdir()
        fb=native_fbank(t/'mix',pcm[:,None],commands)
        proof=dict(kaldi=read(t/'native/metadata.json'),calls=read(t/'native/commands.json'),fbank_calls=commands)
        save(d/'frontend.json',proof)
    np.savez_compressed(d/'features.npz',fbank=fb,ivectors=iv,enrolled_slots=np.array(active_slots))
    return dict(status='ready',frames=len(fb),slots=active_slots,mix_quantization_max=err,enrollment_quantization_max=enrerr,
          features_sha256=digest(d/'features.npz'),frontend_sha256=digest(d/'frontend.json'))


def main():
    ROOT.mkdir(parents=True,exist_ok=True);rows=read(DATA)['records'];checks={}
    for r in rows:
        key=r['split']+'/'+r['source']+'/'+str(r['start_sample']);d=ROOT/'features'/key;d.mkdir(parents=True,exist_ok=True)
        signature=dict(source=r['arrays_sha256'],metadata=r['metadata_sha256'],config=digest(CFG),driver=digest(__file__))
        if not (d/'complete.json').exists():
            save(d/'complete.json',dict(inputs=signature,**prepare(r,d)))
        v=read(d/'complete.json')
        if v['inputs']!=signature or (v['status']=='ready' and digest(d/'features.npz')!=v['features_sha256']):
            raise ValueError('Changed joint input')
        checks[key]=digest(d/'complete.json');print(key,v['status'],flush=True)
    save(ROOT/'features.json',dict(receipts=checks,inputs_sha256=digest(DATA),config_sha256=digest(CFG)))


if __name__=='__main__':
    main()
