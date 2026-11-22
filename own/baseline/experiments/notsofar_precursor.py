"""Run the cited SC initializer and the available NSD component on the actual challenge microphones."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import kaldiio
import numpy as np
import torch
from baselines.mca_dcf_ds.session_nsd import BANK, window_starts, select_speakers, identity_overlap_mean, binary_segments
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd
from evaluation.io import digest, read_jsonl
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score
from experiments.notsofar_challenge_diarizers import official_reference
from scripts.notsofar_challenge_roster import MANIFEST, OUT as DEVICES
from scripts.serial_experiments import save

OUT=Path('results/metrics/notsofar_challenge_sc_nsd')
PARENT=Path('checkpoints/dcf_ds/SC_DCF_DS.model')
NATIVE=Path('results/metrics/notsofar_native_whisper')


def read(path):
    return json.loads(path.read_text())


def infer(front, model, bank):
    meta=read(front/'metadata.json');speakers=meta['speakers']
    if meta['conditioning']!='estimated' or meta['fbank_provenance']['frame_shift_ms']!=10:
        raise ValueError('Expected estimated enrollment and 10 ms native clock')
    with np.load(front/'features.npz') as f:
        x,e,p=(f[k] for k in ['fbank','ivectors','initial_activity'])
    rng=np.random.RandomState(2026);starts=window_starts(len(x))
    ids=[];padding=[];logits=[]
    torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.inference_mode():
        for t in starts:
            prior=p[:,t:t+800].copy()
            chosen=select_speakers(prior)
            pad=rng.choice(len(bank),4-len(chosen),replace=False)
            prior[:,prior.sum(axis=0)>=2]=0
            initial=np.concatenate([prior[chosen],np.zeros((len(pad),800),np.float32)])
            tensors=[torch.from_numpy(np.ascontiguousarray(v)).unsqueeze(0).cuda() for v in (x[t:t+800].T,np.concatenate([e[chosen],bank[pad]]),initial)]
            logits.append(model(*tensors).cpu())
            ids.append(list(chosen)+[-1]*len(pad));padding.append(pad.tolist())
    post=torch.cat(logits).sigmoid().numpy()
    if not np.isfinite(post).all():raise ValueError('Invalid native posterior')
    prob,cov,_=identity_overlap_mean(post,starts,ids,len(x),len(speakers))
    torch.cuda.synchronize()
    return dict(probabilities=prob,coverage=cov,slots=np.asarray(ids),starts=np.array(starts)),binary_segments(prob>.5,speakers,np.arange(len(x)+1)*.01),padding,time.perf_counter()-start


def process(item,s,device,target,model,bank,keys):
    sid=s['session'];rec=next(r for r in s['recordings'] if r['recording']==device)
    if rec['channels']!=7 or len(rec['audio_paths'])!=7 or rec['sample_rate']!=16000:raise ValueError('Unexpected physical recording')
    path=rec['audio_paths'][0]
    if digest(path)!=item:raise ValueError('Native speaker and ASR inputs do not match')
    target.mkdir(exist_ok=True,parents=True)
    protocol=target.parents[1]/'protocol.json'
    if (target/'complete.json').exists():
        r=read(target/'complete.json')
        if r['protocol_sha256']!=digest(protocol) or any(digest(target/f)!=v for f,v in r['files'].items()):raise ValueError('Invalid SC/NSD receipt')
        return
    begin=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        work=Path(tmp)
        args=dict(dataset='notsofar',session=sid,recording=device,audio_path=path,channel=0,sample_rate=16000,duration=rec['duration'])
        plan=work/'audio.json';save(plan,[args])
        commands=[['.venv/bin/python','-m','baselines.mca_dcf_ds.initial_clustering','--input',str(plan),'--output',str(work/'sc')],
                  ['.venv/bin/python','-m','baselines.mca_dcf_ds.kaldi_features','--dataset','notsofar','--session',sid,'--recording',device,'--prior',str(target/'sc_prior.json'),'--output',str(work/'front'),'--fbank-frame-shift-ms','10']]
        save(target/'audio_input.json',args)
        with (target/'sc.log').open('w') as f:subprocess.run(commands[0],stdout=f,stderr=subprocess.STDOUT,check=True)
        sc=work/'sc/000'
        prior=read(sc/'prior.json')
        prior['provenance']['metadata_path']=str(target/'sc_metadata.json')
        save(target/'sc_prior.json',prior)
        for name in ['metadata','commands']:shutil.copyfile(sc/(name+'.json'),target/('sc_'+name+'.json'))
        with (target/'frontend.log').open('w') as f:subprocess.run(commands[1],stdout=f,stderr=subprocess.STDOUT,check=True)
        front=work/'front'
        for name in ['metadata','commands']:shutil.copyfile(front/(name+'.json'),target/('frontend_'+name+'.json'))
        torch.cuda.reset_peak_memory_stats();arr,pred,pad,elapsed=infer(front,model,bank)
        inference_s=time.perf_counter()-begin
        framefile=target/'posterior.npz';np.savez_compressed(framefile,**arr)
        save(target/'padding.json',[[keys[i] for i in row] for row in pad])
        profiles={'spectral_clustering':prior['segments'],'SC_initialized_NSD':pred}
        save(target/'profiles.json',profiles);save(target/'commands.json',commands)
        results={};ref,uem=official_reference(s,work)
        with gzip.open(target/'per_turn.jsonl.gz','wt') as f:
            for name,segments in profiles.items():
                d=diarization(s['utterances'],segments,s['uem'],0.,False)
                check=nist_score('input',dict(segments=segments),ref,uem,work)
                delta=max(abs(d[k]-v) for k,v in check.items())
                if delta>.005001:raise ValueError('NIST numerator differs')
                results[name]=dict(**d,nist=check,max_abs_nist_error_s=delta)
                for row in attach_prediction(s,device,name,segments,d):
                    row.update(channel_subset=[0],runtime=read(target/'sc_metadata.json')['seconds'] if name=='spectral_clustering' else inference_s)
                    f.write(json.dumps(row,allow_nan=False)+'\n')
    save(target/'metrics.json',results)
    outputs=['audio_input.json','sc_metadata.json','sc_commands.json','sc_prior.json','frontend_metadata.json','frontend_commands.json','posterior.npz','padding.json','profiles.json','commands.json','per_turn.jsonl.gz','metrics.json']
    save(target/'complete.json',dict(session=sid,recording=device,source_sha256=item,protocol_sha256=digest(protocol),files={f:digest(target/f) for f in outputs},
         seconds=inference_s,model_and_stitch_s=elapsed,source_seconds=rec['duration'],peak_cuda_bytes=torch.cuda.max_memory_allocated(),windows=len(arr['starts'])))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],default='dev');ap.add_argument('--first-pair',action='store_true');ap.add_argument('--parity',action='store_true');a=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(2026);np.random.seed(2026);torch.set_num_threads(2)
    model,prov=load_predecessor_nsd(PARENT);model.eval()
    with kaldiio.ReadHelper('ark:'+BANK) as reader:rows=list(reader)
    keys=[k for k,_ in rows];bank=np.stack([v for _,v in rows]).reshape(len(rows),100)
    if a.parity:
        d=Path('results/metrics/nsd_full_cohort/dev/000')
        arr,pred,pad,_=infer(d/'frontend',model,bank)
        with np.load(d/'nsd/stitched.npz') as z:
            delta=float(np.abs(arr['probabilities']-z['activity']).max())
            if delta>1e-6 or not np.array_equal(arr['coverage'],z['speaker_coverage']):raise ValueError('Stitched posterior or slot coverage differs')
        m=read(d/'nsd/windows.json')
        if pred!=read(d/'nsd/summary.json')['prediction']['segments'] or arr['slots'].tolist()!=m['global_slot_indices'] or [[keys[i] for i in v] for v in pad]!=m['protocol']['padding_bank_identifiers']:raise ValueError('Different prior, padded slots or activity decisions')
        save(OUT/'parity.json',dict(frames=len(arr['coverage'].T),windows=len(arr['starts']),max_posterior_delta=delta,
            original_sha256=digest(d/'nsd/stitched.npz'),source_sha256=digest(__file__),parent_sha256=digest(PARENT)))
        return
    if read(OUT/'parity.json')['source_sha256']!=digest(__file__):raise ValueError('Native parity required')
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']==a.split}
    if a.split=='dev':
        roster={k:read(NATIVE/'dev'/k/'complete.json')['input_sha256'] for k in read(NATIVE/'dev/inference_complete.json')['receipts']}
    else:
        if not (OUT/'dev/completion.json').is_file():raise ValueError('Development run required')
        entries=read(DEVICES/'roster.json')
        roster={r['session']+'/'+r['recording']:r['input_sha256'][0] for r in entries}
    base=OUT/a.split;base.mkdir(exist_ok=True)
    protocol=dict(roster=roster,bank_sha256=digest(BANK),bank_role='Cited CHiME7 training-set i-vector padding. Padding outputs are dropped. The challenge meetings are from the subsequent NOTSOFAR release.',
        seed=2026,source_sha256=digest(__file__),parent=prov,frontend_sha256=digest('baselines/mca_dcf_ds/kaldi_features.py'),sc_sha256=digest('baselines/mca_dcf_ds/initial_clustering.py'),
        scope='SC and SC-initialized published NSD branch on physical microphone zero. No GT in the features or model. LibriCSS precursor transfer to the original NOTSOFAR evaluation devices. No independent RTM/MC weights.')
    p=base/'protocol.json'
    if p.exists() and read(p)!=json.loads(json.dumps(protocol)):raise ValueError('Changed SC/NSD protocol')
    save(p,protocol)
    receipts={}
    for key,h in sorted(roster.items())[:2 if a.first_pair else None]:
        sid,device=key.split('/')
        process(h,sessions[sid],device,base/key,model,bank,keys)
        receipts[key]=digest(base/key/'complete.json')
        print('sc+nsd',key,len(receipts),flush=True)
    save(base/('first_pair.json' if a.first_pair else 'completion.json'),dict(devices=len(receipts),receipts=receipts,protocol_sha256=digest(p)))


if __name__=='__main__':main()
