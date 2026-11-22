"""Replay the released FCP data term and source-image metrics on existing 400-step estimates."""
from pathlib import Path
import json
import sys
import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from evaluation.io import digest, read_jsonl, write_jsonl, load_audio
from evaluation.metrics import si_sdr
from experiments.four_array_validation import ROOT,MANIFEST
from experiments.notsofar_extractor_analysis import OUT as MATCH, MCA, assign, full_outputs
from scripts.serial_experiments import save
sys.path.insert(0,str(Path('vendor/arraydps').resolve()))
from src.FCP import FCP_V1
from src.IVA import IVA
from sdr import calc_sdr

OUT=Path('results/metrics/method_reliability/arraydps')


def db(num,den):
    return float(10*np.log10(max(float(num),1e-30)/max(float(den),1e-30)))


def metrics(refs,i,est):
    a=refs-refs.mean(1,keepdims=True)
    y=est-est.mean()
    t=a[i]*(a[i]@y)/(a[i]@a[i])
    proj=a.T@np.linalg.lstsq(a.T,y,rcond=None)[0]
    interf=proj-t
    residual=y-proj
    return dict(si_sdr=si_sdr(refs[i],est),official_sdr=float(calc_sdr(est[None],refs[i:i+1])[0]),
        waveform_sdr=db(np.dot(refs[i],refs[i]),((refs[i]-est)**2).sum()),
        target_interference_db=db(t@t,interf@interf),projected_residual_db=db(proj@proj,residual@residual))


def fit(F,anchors,mics):
    _,images=F(anchors,mics)
    loss=(images.sum(1)-mics).square().sum(-1).mean().item()
    energy=mics.square().sum(-1).mean().item()
    return images.numpy()[0],dict(array_squared_error=loss,array_reconstruction_snr=db(energy,loss),
        anchor_error_mic0=(anchors.sum(1)-mics[:,0]).square().sum().item())


@torch.no_grad()
def synthetic():
    torch.set_num_threads(2)
    timing={(r['source'],r['crop_start_sample'],r['slot']):r for r in read_jsonl(MCA/'sources.jsonl')}
    rows=[];fits=[]
    for r in read_jsonl(MATCH/'manifest.jsonl'):
        d=MATCH/r['session'];ids=r['reference_slots'];k=len(ids)
        assert digest(r['original_arrays'])==r['original_sha256']
        m=timing[r['source'],r['start'],ids[0]];span=slice(m['score_start']//2+32,m['score_end']//2-32)
        cols=json.loads(Path(r['metadata']).read_text())['columns']
        with np.load(r['original_arrays']) as z:
            def waveform(key):
                return resample_poly(z[key][:,0].astype(float)/float(cols[key+'_scale']['values']),1,2,axis=0)
            raw=waveform('mixture');noise=waveform('gt_noise');early=waveform('gt_spk_direct_early_echoes')
            full=early+waveform('gt_spk_reverb')
        closure=db(raw@raw,((raw-noise-full.sum(1))**2).sum())
        audio,sr=sf.read(d/'native_mix.wav',dtype='float32')
        assert sr==16000 and closure>50
        for sub in ['four','seven']:
            folder=d/sub;run=json.loads((folder/'run.json').read_text());ch=run['channels'];n=len(ch)
            assert run['steps']==400 and run['hop_length']==128 and run['recipe']=='official_code'
            y=torch.from_numpy(resample_poly(audio[:,ch],1,2,axis=0).T.copy())[None]
            v=torch.from_numpy(full_outputs(folder,'trial0_virtual_s{}.wav',k,8000)).float()[None]
            final=full_outputs(folder,'trial0_reference_s{}.wav',k,8000)
            fcp=FCP_V1(n_fft=512,hop_length=128,win_length=512,lambda_reg=.002,n_frames_past=13,n_frames_future=0,fcp_epsilon=.001)
            images,final_fit=fit(fcp,v,y)
            diff=db((final**2).sum(),((images[:,0]-final)**2).sum())
            assert diff>65, (r['session'],sub,diff)
            nfft=2**int(np.ceil(np.log2(y.shape[-1])))
            iva=IVA(n_fft=2048,hop_length=256,win_length=2048,n_iter=100,n_src_iva=min(n,k+1),n_outs=k,
                    proj_back_mic=0,model='gauss',use_tiss=True,blank_frequency_start=1025)
            torch.manual_seed(2026)
            warm=iva(torch.nn.functional.pad(y,(0,nfft-y.size(-1))))[...,:y.size(-1)]
            initial,warm_fit=fit(fcp,warm,y)
            fits.append(dict(crop=r['session'],channels=n,input_decomposition_snr_db=closure,
                 cpu_vs_saved_image_snr_db=diff,receipt=digest(folder/'run.json'),IVA=warm_fit,posterior400=final_fit))
            for target,truth in [('early',early[span][:,ids].T),('early_plus_late',full[span][:,ids].T)]:
                for method,out in [('mixture',None),('iva_fcp',initial[:,0,span]),('posterior400',final[:,span])]:
                    permutation=assign(truth,out) if out is not None else {}
                    for i,slot in enumerate(ids):
                        j=permutation[i][0] if out is not None else None
                        est=raw[span] if j is None else out[j]
                        rows.append(dict(crop=r['session'],scene=r['source'],channels=n,target=target,method=method,slot=slot,
                            stream=j,identity_order_si_sdr=si_sdr(truth[i],out[i]) if out is not None else None,**metrics(truth,i,est)))
            print(r['session'],n,round(diff,2),flush=True)
    write_jsonl(OUT/'source_images.jsonl',rows);write_jsonl(OUT/'data_terms.jsonl',fits)
    means={}
    for r in rows:
        key=f"{r['channels']}/{r['target']}/{r['method']}"
        means.setdefault(key,[]).append(r)
    return {k:{m:float(np.mean([r[m] for r in g])) for m in ('si_sdr','official_sdr','waveform_sdr','target_interference_db','projected_residual_db')} for k,g in means.items()}


def meetings():
    sessions={(s['dataset'],s['session']):s for s in read_jsonl(MANIFEST)}
    rows=[]
    for p in sorted(ROOT.glob('case_*/score.json')):
        r=json.loads(p.read_text());s=sessions[r['dataset'],r['session']]
        rec=next(a for a in s['recordings'] if a['recording']==r['recording'])
        a,sr=load_audio(rec,r['start'],r['start']+r['duration'],[0,1,2]);assert sr==16000
        x=resample_poly(a,1,2,axis=0)
        outs=[]
        for j in range(2):
            w,hz=sf.read(p.parent/'separator'/f'trial0_reference_s{j}.wav')
            assert hz==8000 and len(w)==len(x)
            outs.append(w)
        corr=float(abs(np.corrcoef(outs)[0,1]))
        scores={k:{field:r['scores'][k]['score'][field] for field in ['errors','length','insertions','deletions','substitutions']} for k in ['raw','oracle']}
        text=[r['scores']['oracle']['hyp'][str(i)] for i in range(2)]
        rows.append(dict(case=r['case'],dataset=r['dataset'],count=r['count'],raw_rms_dbfs=db((x**2).mean(),1),
            separated_rms_dbfs=[db((w**2).mean(),1) for w in outs],abs_stream_corr=corr,
            identical_nonempty_text=bool(text[0] and text[0]==text[1]),empty_text_streams=sum(not t for t in text),
            amplitude_ge_one=sum(int((abs(w)>=1).sum()) for w in outs),score=scores,
            reconstruction_snr=r['sampler']['mixture_reconstruction_snr_db'],original=digest(p)))
    write_jsonl(OUT/'meeting_errors.jsonl',rows)
    return {ds:{method:{field:sum(r['score'][method][field] for r in rows if r['dataset']==ds) for field in rows[0]['score'][method]}
        for method in ['raw','oracle']} for ds in ['libricss','notsofar']}

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    save(OUT/'summary.json',dict(meetings=meetings(),source_images=synthetic(),code=digest(__file__)))
