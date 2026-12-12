"""Match retained full-precision estimates and their frozen AMP per-scene acoustic metrics."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import scipy.fft as fft
import soundfile as sf
from pesq import pesq
from pystoi import stoi

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=(ROOT/'.artifacts').resolve()
HISTORY=ROOT/'audit/spatex-ditd-followup'
sys.path.insert(0,str(ROOT/'recipes'))
from spatex_official_20261202_independent_score import si_snr,snr
NAMES={'si_snri':'reference_scale_invariant_signal_noise_ratio_i','snri':'reference_signal_noise_ratio_i',
       'ild':'delta_ILD_mean','ipd':'delta_IPD_mean','ditd':'delta_ITD_gccphat_mean',
       'pesq':'pesq_nb','stoi':'stoi'}
LIMITS=dict(si_snri=.001,snri=.001,ild=.001,ipd=.005,ditd=.0001,pesq=.0001,stoi=.00001)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(512*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))

def audio(p,h):
    if sha(p)!=h:
        raise ValueError('Wrong audio bytes '+str(p))
    wav,sr=sf.read(str(p),dtype='float32',always_2d=True)
    assert sr==8000 and len(wav)==16000
    return np.ascontiguousarray(wav.T)

def spectra(w):
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(w,((0,0),(128,128)),mode='reflect'),256,axis=-1)
    return fft.rfft(frames[:,::128],axis=-1)

def metrics(y,t,m):
    assert y.shape==t.shape==m.shape and np.isfinite(y).all()
    o,ref,mix=[w[0].astype('f8') for w in (y,t,m)]
    eps=np.finfo(np.float32).eps
    f_y,f_t=spectra(y),spectra(t)
    l_y,l_t=[np.fft.rfft(w.astype('f8'),n=32768) for w in (y,t)]
    e_y,e_t=[np.einsum('ij,ij->i',w.astype('f8'),w.astype('f8')) for w in (y,t)]
    ild,ipd,step=[],[],[]
    def lag(cross):
        c=np.fft.irfft(cross/(np.abs(cross)+eps))
        return np.concatenate([c[-8:],c[:9]]).argmax()-8
    for i,j in zip(*np.triu_indices(len(y),1)):
        for a,b in [(i,j),(j,i)]:
            ild.append(abs(10*np.log10(e_y[a]/(e_y[b]+eps))-10*np.log10(e_t[a]/(e_t[b]+eps))))
        cp=f_y[i]*f_y[j].conj()
        ct=f_t[i]*f_t[j].conj()
        ipd.append(np.mean(np.abs(np.angle(cp*ct.conj()))))
        step.append(abs(lag(l_y[i]*l_y[j].conj())-lag(l_t[i]*l_t[j].conj())))
    return dict(si_snri=float(si_snr(o,ref)-si_snr(mix,ref)),snri=float(snr(o,ref)-snr(mix,ref)),
                ild=float(np.mean(ild)),ipd=float(np.mean(ipd)),ditd=float(125.*np.mean(step)),
                pesq=float(pesq(8000,t[0],y[0],'nb')),stoi=float(stoi(t[0],y[0],8000,extended=False)))

def control():
    fixed='1_4ch_fixed'
    root=ART/'outputs/spatex-recovered-seed'
    run=root/'table-cuda'/fixed/'500'
    done=read(run/'completed.json')
    bind=read(HISTORY/'control.json')
    assert sha(run/done['csv'])==done['csv_sha256']==bind['saved_scene_csv_sha256']
    mp=root/(fixed+'-500-inputs.json')
    assert sha(mp)==bind['target_manifest_sha256']
    index=read(mp)
    rows=sorted(csv_rows(run/done['csv']),key=lambda r:r['sample_id'])[:8]
    errors={k:0. for k in NAMES}
    for row in rows:
        uid=row['sample_id']
        pred=run/'waveforms'/(uid+'.npz')
        assert sha(pred)==done['waveforms'][uid]['file_sha256']
        with np.load(str(pred),allow_pickle=False) as z:
            y=z['output']
        tgt,mix=[audio(root/'data/seg_2s'/fixed/k/(uid+'.wav'),index['sha256'][uid][index['file_order'].index(k)])
                 for k in ('target','mixture')]
        vals=metrics(y,tgt,mix)
        for k,column in NAMES.items():
            errors[k]=max(errors[k], abs(vals[k]-float(row[column])))
    return dict(scenes=[r['sample_id'] for r in rows],max_abs=errors,passes={k:e<=LIMITS[k] for k,e in errors.items()})

def main():
    c=control()
    print('same-wave controls',c,flush=True)
    old=ART/'outputs/spatex-official-20261202'
    data=ART/'data/spatex-official-testsets-e644e84'
    signed=read(HISTORY/'provenance.json')['file_sha256']
    assert sha(data/'files.sha256')==signed['artifact/data/spatex-official-testsets-e644e84/files.sha256']
    bindings={str(Path(key)):h for h,key in [s.split() for s in (data/'files.sha256').read_text().splitlines()]}
    assert sha(HISTORY/'retained.csv')=='c7b4dd84fcf0d9af79aadef887b362dd54499493f36e84326a85652fdfaed1bb'
    assert sha(HISTORY/'scenes.csv')=='0ce35253adb8e1b9179ad5102f93ce5b7600fcda427ed8130e66f6c69b5eb08a'
    ditd={(r['subset'],r['scene']):float(r['ditd_us']) for r in csv_rows(HISTORY/'scenes.csv')}
    acoust=read(ROOT/'evidence/inputs/spatex-official-independent-20261202.json')['subsets']
    retained=csv_rows(HISTORY/'retained.csv')
    rows=[]
    for nch in (9,10):
        subset=str(nch)+'ch_unmatch'
        gp={}
        for side in ('A','B'):
            p=old/('eval-'+side)/'per_scene/seg_2s'/subset/('spatex_variable_budget'+str(nch))/'per_sample.csv'
            assert sha(p)==signed['artifact/'+str(p.relative_to(ART))]
            gp[side]={r['sample_id']:r for r in csv_rows(p)}
            assert len(gp[side])==500
        prior={r['sample_id']:r for r in acoust[subset]['rows']}
        panel=[r for r in retained if r['subset']==subset]
        assert [int(r['scene']) for r in panel]==list(range(0,500,20))
        for r in panel:
            uid=r['scene']
            y=audio(ART/r['artifact_path'],r['wav_sha256'])
            assert hashlib.sha256(y.T.copy().tobytes()).hexdigest()==r['float32_interleaved_sha256']
            base=Path(subset)/'data/seg_2s'/subset
            t,m=[audio(data/'extracted'/base/k/(uid+'.wav'),bindings[str(base/k/(uid+'.wav'))]) for k in ('target','mixture')]
            vals=metrics(y,t,m)
            assert abs(vals['ditd']-ditd[subset,uid])<1e-8
            assert all(abs(vals[k]-prior[uid][k])<1e-8 for k in ('si_snri','snri'))
            first=gp['A'][uid]
            assert all(first[name]==gp['B'][uid][name] for name in NAMES.values())
            amp={k:float(first[name]) for k,name in NAMES.items()}
            changes={k:vals[k]-amp[k] for k in NAMES}
            steps=round(amp['ditd']*(nch*(nch-1)//2)/125)
            same=steps==round(vals['ditd']*(nch*(nch-1)//2)/125)
            rows.append(dict(subset=subset,scene=uid,same_lag_sum=same,cpu=vals,amp=amp,cpu_minus_amp=changes))
    groups={}
    for name,group in [('all',rows),('same_lag_sum',[r for r in rows if r['same_lag_sum']]),
                        ('different_lag_sum',[r for r in rows if not r['same_lag_sum']])]:
        groups[name]=dict(n=len(group),metrics={})
        for k in NAMES:
            ds=[r['cpu_minus_amp'][k] for r in group]
            if ds:
                groups[name]['metrics'][k]=dict(mean=statistics.mean(ds),mean_abs=statistics.mean(map(abs,ds)),min=min(ds),max=max(ds))
    out=dict(registration_sha256=sha(HERE/'perceptual-registration.md'),script_sha256=sha(Path(__file__)),
             release=read(HERE/'release-protocol.json')['tree'],metric_control=c,groups=groups,rows=rows)
    dst=HERE/'perceptual-panel.json'
    tmp=dst.with_suffix('.pending')
    tmp.write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    tmp.replace(dst)
    print(groups['all'])
if __name__=='__main__':
    main()
