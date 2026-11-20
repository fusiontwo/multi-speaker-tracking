"""A3: public TD-SpeakerBeam versus blind SC CSS, including absent targets."""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from .common import ROOT,SR,dump,append,progress,sha,model_output_length
from .models import AcousticModels
from .metrics import sisdr,wer,quality

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    root=Path(args.source_root) if getattr(args,'source_root',None) else ROOT/'data/LibriSpeech/dev-clean';speakers=sorted(p for p in root.iterdir() if p.is_dir())
    normalized_asr=getattr(args,'normalize_asr',False)
    if len(speakers)<15:raise RuntimeError('Need at least 15 clean speaker identities')
    sys.path.insert(0,str(ROOT/'vendor/speakerbeam/src'))
    from models.td_speakerbeam import TimeDomainSpeakerBeam
    ckpt=ROOT/'vendor/speakerbeam/example/model.pth'
    state=torch.load(ckpt,map_location='cpu',weights_only=False)
    tse=TimeDomainSpeakerBeam(**state['model_args']);tse.load_state_dict(state['state_dict']);tse.eval().cuda()
    from css.css import CssCfg,separate_and_stitch
    from css.helpers import load_css_model
    blind=load_css_model(ROOT/'models/css/css-models/notsofar/conformer1.0/sc')[0].eval()
    models=AcousticModels(asr=True,embedding=True)
    dump(out/'protocol.json',dict(checkpoint=str(ckpt),sha256=sha(ckpt),metadata={k:state.get(k) for k in ['dataset','task','licenses']},
         source=str(root),ASR_normalization='Peak match to mixture' if normalized_asr else 'Unnormalized original decoder output; see separate amplitude correction',
         sample_rate=8000,K=[2,3],SIR=[-10,-5,0,5,10],enrollment_seconds=[1,3,5,10],target_present=[True,False],
         paired_repeats=args.repeats,smoke_only=args.smoke,SI_SDR_reference='band-limited dry target at 8 kHz',
         target_absent_false_extraction='output/input mean-square power > -20 dB; includes all non-abstaining speech leakage',
         blind_baseline='NOTSOFAR SC CSS, enrollment ECAPA selects among three output streams; oracle best SI-SDR also reported',
         capability='TD-SpeakerBeam example trained for 2-source 8 kHz extraction; K=3 is explicit stress test',
         absent_rule='Identical K-speaker mixture; enrollment is replaced by a disjoint held-out speaker not in that mixture'))
    dump(out/'length_policy.json',dict(policy='Preserve model time zero; right-zero-fill short convolution tails to full input duration, never truncate the reference',max_missing_samples_8khz=256))
    records=[];done=set();path=out/'trials.jsonl'
    if path.exists():records=[json.loads(l) for l in path.read_text().splitlines()];done={r['id'] for r in records}
    for rep in range(args.repeats):
        rng=np.random.default_rng(20261116+rep);chosen=[speakers[i] for i in rng.choice(len(speakers),4,replace=False)]
        sources=[];enroll=[];source_paths=[]
        for spk in chosen:
            files=sorted(spk.glob('*/*.flac'));cut=len(files)//2
            query=next(p for p in files[cut:] if 4<=sf.info(p).duration<=15)
            x,fs=sf.read(query,dtype='float32');sources.append(resample_poly(x,1,2).astype(np.float32));source_paths.append(str(query))
            chunks=[]
            for p in files[:cut]:
                a,fs=sf.read(p,dtype='float32');chunks.append(a)
                if sum(map(len,chunks))>=10*SR:break
            enroll.append(resample_poly(np.concatenate(chunks)[:10*SR],1,2).astype(np.float32))
        n=len(sources[0]);sources=[np.pad(x,(0,n-len(x))) if len(x)<n else x[:n] for x in sources]
        sources=[x/max(float(np.sqrt(np.mean(x*x))),1e-8)*.05 for x in sources]
        qp=Path(source_paths[0]);texts=dict(line.strip().split(' ',1) for line in next(qp.parent.glob('*.trans.txt')).read_text().splitlines())
        reference=texts[qp.stem]
        for k,sir,present in itertools.product([2,3],[0] if args.smoke else [-10,-5,0,5,10],[True,False]):
            target=sources[0];inter=sum(sources[1:k]);inter*=np.sqrt(np.sum(target**2)*10**(-sir/10)/max(np.sum(inter**2),1e-12))
            mixture=inter+target;input16=resample_poly(mixture,2,1).astype(np.float32)
            t=time.perf_counter()
            with torch.inference_mode():bs,_=separate_and_stitch(input16[None,:,None],blind,SR,torch.device('cuda'),CssCfg(show_progressbar=False))
            torch.cuda.synchronize();blind_seconds=time.perf_counter()-t
            bs=[resample_poly(np.asarray(s).ravel(),1,2) for s in bs];blind_lengths=[len(s) for s in bs]
            bs=[model_output_length(s,n,max_pad=256) for s in bs]
            b_embeddings=[models.embed(resample_poly(s,2,1).astype(np.float32)) for s in bs]
            for length in ([1,10] if args.smoke else [1,3,5,10]):
                tid=f'{rep}:{k}:{sir}:{present}:{length}'
                if tid in done:continue
                registration=enroll[0 if present else k][:length*8000];t=time.perf_counter()
                with torch.inference_mode():estimate=tse(torch.tensor(mixture[None],device='cuda'),torch.tensor(registration[None],device='cuda')).cpu().numpy().ravel()
                tse_length=len(estimate);estimate=model_output_length(estimate,n,max_pad=256)
                torch.cuda.synchronize();elapsed=time.perf_counter()-t
                enrollment_e=models.embed(resample_poly(registration,2,1).astype(np.float32))
                chosen_stream=int(np.argmax([e@enrollment_e for e in b_embeddings]));blind_estimate=bs[chosen_stream]
                estimates={'speakerbeam':estimate,'blind_css_enrollment_selection':blind_estimate}
                example=out/'audio'/tid.replace(':','_');example.mkdir(parents=True,exist_ok=True)
                sf.write(example/'mixture.wav',mixture,8000,subtype='FLOAT')
                sf.write(example/'enrollment.wav',registration,8000,subtype='FLOAT')
                if present:sf.write(example/'target_reference.wav',target,8000,subtype='FLOAT')
                scores={}
                for name,estimate in estimates.items():
                    sf.write(example/(name+'.wav'),estimate,8000,subtype='FLOAT')
                    ratio=float(10*np.log10((np.mean(estimate**2)+1e-12)/(np.mean(mixture**2)+1e-12)))
                    from .tse_amplitude_audit import amplitude_views
                    official,projected,amplitude=amplitude_views(estimate,mixture)
                    asr=models.transcribe(resample_poly(official if normalized_asr else estimate,2,1).astype(np.float32))
                    s=sisdr(target.copy(),estimate.copy()) if present else None
                    base=sisdr(target.copy(),mixture.copy()) if present else None
                    scores[name]=dict(si_sdr=s,si_sdri=s-base if s is not None and base is not None else None,output_input_power_db=ratio,
                        projected_output_input_power_db=amplitude['projected_output_input_power_db'],normalized_asr_input=normalized_asr,
                        si_sdr_undefined_reason='silent output' if present and s is None else None,
                        quality=quality(target,estimate,8000) if present else None,
                        target_absent_false_extraction=bool(ratio>-20) if not present else None,
                        interference_cosine=float(abs(np.dot(estimate,inter))/(np.linalg.norm(estimate)*np.linalg.norm(inter)+1e-12)),
                        asr=asr,target_wer=wer(reference,asr['text']) if present else None)
                row=dict(id=tid,repeat=rep,K=k,SIR=sir,target_present=present,enrollment_seconds=length,
                    source_files=source_paths,enrolled_speaker=chosen[0 if present else k].name,
                    mixture_speakers=[s.name for s in chosen[:k]],target_reference_text=reference if present else None,blind_stream=chosen_stream,
                    speakerbeam_seconds=elapsed,blind_seconds=blind_seconds,audio_seconds=n/8000,metrics=scores,
                    audio_artifacts=str(example),
                    original_output_samples=dict(speakerbeam=tse_length,blind_css=blind_lengths),reference_samples=n,
                    blind_oracle_si_sdr=max((v for s in bs if (v:=sisdr(target.copy(),s.copy())) is not None),default=None) if present else None)
                append(path,row);records.append(row)
        progress('A3',repeat=rep,n_trials=len(records))
    expected=args.repeats*(8 if args.smoke else 80)
    if len({r['id'] for r in records})!=expected:raise RuntimeError('Incomplete TSE condition grid')
    dump(out/'summary.json',dict(n_trials=len(records),expected_trials=expected,status='completed',target_absent_trials=sum(not r['target_present'] for r in records)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('--repeats',type=int,default=5);p.add_argument('--smoke',action='store_true')
    p.add_argument('--source-root');p.add_argument('--normalize-asr',action='store_true')
    run(p.parse_args())
