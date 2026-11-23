"""Real-array four-stream MC inference using the estimated native SC enrollments and trained NSD."""
import argparse
import importlib
import json
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import kaldiio
import numpy as np
import soundfile as sf
import torch
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd,MCSeparator
from experiments import notsofar_precursor as precursor
from experiments.notsofar_adapted_separation import separate
from evaluation.io import digest,load_audio,read_jsonl,write_jsonl
from scripts.serial_experiments import save


def require_acceptance(receipt,weight):
    result=json.loads(receipt.read_text())
    protocol=receipt.parent/'protocol.json'
    if digest(protocol)!=result['protocol'] or digest(receipt.parent/'sources.csv')!=result['table']:
        raise ValueError('Controlled separation measurements changed')
    plan=json.loads(protocol.read_text())
    if (plan.get('decoder')!='identity_stitched' or plan.get('decoder_code')!=digest('baselines/mca_dcf_ds/continuous_mc.py')
            or digest('configs/mca_separation_acceptance.json')!=plan['config_sha256']
            or list(plan['weights'].values())!=[digest(weight)]
            or set(result['conditions'])!={'1','2','4'}
            or not result['passed'] or not all(v['passed'] for v in result['conditions'].values())):
        raise ValueError('Selected checkpoint has not passed fixed-identity single, two- and four-speaker separation')


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('--model-dir',required=True,type=Path);p.add_argument('--session',required=True)
    p.add_argument('--dataset',choices=['notsofar','libricss'],default='notsofar')
    p.add_argument('--recording',default='mc_plaza_0');p.add_argument('--output',required=True,type=Path)
    p.add_argument('--acceptance',type=Path,help='Measured controlled separation result for the selected weights')
    p.add_argument('--diagnostic',action='store_true',help='Allow an unqualified branch for trace inspection')
    a=p.parse_args(argv);out=a.output
    summary=precursor.read(a.model_dir/'summary.json');path=a.model_dir/'selected.pt'
    if digest(path)!=summary['checkpoint_sha256']:raise ValueError('Invalid selected checkpoint')
    if not a.diagnostic:
        if not a.acceptance:p.error('A controlled speaker-separation receipt is required for a qualified run')
        require_acceptance(a.acceptance,path)
    if (out/'complete.json').is_file():raise FileExistsError('Preserve completed native inference')
    out.mkdir(parents=True,exist_ok=True)
    saved=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    if saved['slots']!=4 or saved['protocol_sha256']!=digest(a.model_dir/'protocol.json'):raise ValueError('Wrong model')
    s=next(z for z in read_jsonl(precursor.MANIFEST) if z['session']==a.session and z['dataset']==a.dataset)
    rec=next(r for r in s['recordings'] if r['recording']==a.recording)
    if rec['channels']!=7 or rec['sample_rate']!=16000:raise ValueError('Seven synchronized 16 kHz channels required')
    cached=precursor.OUT/s['split']/s['session']/a.recording
    protocol=dict(model=summary['checkpoint_sha256'],inputs=[digest(f) for f in rec['audio_paths']],
        session=s['session'],recording=a.recording,window_samples=204800,hop_samples=102400,local_slots=4,
        device='cuda',seed=2026,stft_frame=1024,stft_step=256,code=digest(__file__),
        prior='Estimated x-vector spectral clustering computed on raw ch0, SC frontend reused if its waveform matches.')
    pp=out/'protocol.json'
    if pp.exists() and precursor.read(pp)!=protocol:raise ValueError('Invalid previous run')
    save(pp,protocol)
    torch.set_num_threads(2);torch.manual_seed(2026);torch.cuda.manual_seed_all(2026)
    start=perf_counter()
    audio,sr=load_audio(rec)
    with tempfile.TemporaryDirectory(dir=out) as temp:
        work=Path(temp);front=work/'frontend'
        if (cached/'complete.json').exists():
            item=precursor.read(cached/'complete.json');prior=cached/'sc_prior.json'
            if item['source_sha256']!=protocol['inputs'][0] or item['files']['sc_prior.json']!=digest(prior):
                raise ValueError('Incompatible spectral clustering prior')
            sc_s=precursor.read(cached/'sc_metadata.json')['seconds']
        else:
            plan=work/'audio.json';save(plan,[dict(dataset=a.dataset,session=a.session,recording=a.recording,
                audio_path=rec['audio_paths'][0],channel=0,sample_rate=sr,duration=rec['duration'])])
            stage=perf_counter()
            subprocess.run(['.venv/bin/python','-m','baselines.mca_dcf_ds.initial_clustering','--input',str(plan),'--output',str(work/'sc')],check=True)
            sc_s=perf_counter()-stage;prior=work/'sc/000/prior.json'
        subprocess.run(['.venv/bin/python','-m','baselines.mca_dcf_ds.kaldi_features','--dataset',a.dataset,'--session',a.session,
            '--recording',a.recording,'--prior',str(prior),'--output',str(front),'--fbank-frame-shift-ms','10'],check=True)
        nsd,_=load_predecessor_nsd(precursor.PARENT);nsd.load_state_dict(saved['nsd'],strict=True);nsd.eval()
        with kaldiio.ReadHelper('ark:'+precursor.BANK) as reader:bank=np.stack([v for _,v in reader]).reshape(-1,100)
        arr,seg,_,_=precursor.infer(front,nsd,bank);speakers=precursor.read(front/'metadata.json')['speakers']
        del nsd
    network_cls=MCSeparator
    if saved.get('feature_profile')=='sc_magnitude_mvn':
        from baselines.mca_dcf_ds.repair_spatial_transfer import TransferredMC
        network_cls=TransferredMC
    mc=network_cls(channels=7,speakers=4,conformer_config=saved['conformer']);mc.load_state_dict(saved['mc'],strict=True);mc.cuda().eval()
    feature=importlib.import_module('css_conformer_noise_jointrain_800_sc.css_with_conformer.executor.feature')
    stft=feature.STFT(1024,256,window='hann',normalize=True).cuda()
    torch.cuda.reset_peak_memory_stats();tick=perf_counter()
    decoder=separate
    if saved.get('feature_profile')=='sc_magnitude_mvn':
        from baselines.mca_dcf_ds.continuous_mc import separate as decoder
    waves,windows,error=decoder(audio,arr['probabilities'],mc,stft,protocol)
    if not a.diagnostic and any(np.array_equal(waves[i],waves[j]) and np.any(waves[i]) for i in range(len(waves)) for j in range(i)):
        raise ValueError('Different enrolled speakers produced an identical non-silent waveform')
    sep_s=perf_counter()-tick;files=[]
    for i,y in enumerate(waves):
        f=out/f'slot_{i}.wav';sf.write(f,y,sr,subtype='FLOAT')
        files.append(dict(speaker=speakers[i],file=str(f),sha256=digest(f),samples=len(y)))
    write_jsonl(out/'windows.jsonl',windows);save(out/'activity.json',seg)
    save(out/'complete.json',dict(protocol_sha256=digest(pp),segments_sha256=digest(out/'activity.json'),streams=files,
        elapsed_s_including_frontend=perf_counter()-start,SC_cost_s=sc_s,separator_s=sep_s,
        peak_separator_bytes=torch.cuda.max_memory_allocated(),max_raw_roundtrip_error=error,
        acceptance_sha256=digest(a.acceptance) if a.acceptance else None,diagnostic=a.diagnostic,
        scope='Unadapted trained MC-DCF-DS branch, estimated SC enrollment, joint NSD, masks, MVDR and stitched outputs. No reference activity, counts or target boundaries supplied.'))


if __name__=='__main__':main()
