"""Run the declared speaker-disjoint original-domain pilot and score references after inference."""
import csv
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf
import torch
from baselines.patse.supervised_inference import load_supervised
from baselines.patse.session_inference import extract_session
from evaluation.io import digest
from experiments.replay_phase_calibration import ROOT,CFG,CSV,assets,audio

CK=Path('results/metrics/patse_paired_room_supervision/best.pt')


def extract(model,mix,phases,freq):
    x=torch.from_numpy(mix.T.copy()).to('cuda')
    # Each pair's measured delay is in samples at 16 kHz. A positive arrival delay produces negative phase.
    phase=-2*torch.pi*phases[:,None].to('cuda')*freq[None,:]/16000
    y,chunks=extract_session(model,x,phase[None],seam_policy='midpoint_cut_with_zero_tail_padding')
    a=y[0].cpu().numpy()
    if len(a)!=len(mix) or not np.isfinite(a).all():raise ValueError('Incomplete target stream')
    return a,chunks


def main():
    lock=json.loads((ROOT/'protocol.json').read_text())
    cal=json.loads((ROOT/'calibration.json').read_text())
    if digest(CFG)!=lock['selection_sha256'] or digest(CK)!=lock['checkpoint_sha256']:raise ValueError('Changed task inputs')
    steering={(r['location'],r['speaker']):r for r in cal['profiles']}
    if len(steering)!=12 or not all(r['within_diameter_and_one_sample'] for r in steering.values()):
        raise ValueError('Calibration exceeded the physical array bound; no estimated configuration will be silently substituted.')
    index=assets()
    allrows=list(csv.DictReader(CSV.open()))
    grouped={}
    for row in allrows:
        if row['session_key'] in lock['evaluation']:
            grouped.setdefault(row['recorded_path'],[]).append(row)
    if len(grouped)!=260 or sum(map(len,grouped.values()))!=616:raise ValueError('Unexpected test cohort')
    device='cuda';model,_=load_supervised(CK,device)
    freq=torch.arange(model.win//2+1,device=device)*16000/model.win
    dest=ROOT/'recordings';dest.mkdir(exist_ok=True)
    conf=dict(runner=digest(__file__),calibration=digest(ROOT/'calibration.json'),cohort=digest(ROOT/'protocol.json'),
        whisper_config_sha256=digest('configs/patse_asr.json'),transcriber_sha256=digest('baselines/patse/transcribe.py'))
    frozen=ROOT/'inference_protocol.json'
    if frozen.exists() and json.loads(frozen.read_text())!=conf:raise ValueError('Cannot mix different transfer runs')
    frozen.write_text(json.dumps(conf,indent=2)+'\n')
    env=dict(os.environ)
    env['LD_LIBRARY_PATH']='/home/yereum/miniconda3/envs/dv/lib/python3.11/site-packages/nvidia/cublas/lib:/home/yereum/miniconda3/envs/dv/lib/python3.11/site-packages/nvidia/cudnn/lib:'+env.get('LD_LIBRARY_PATH','')
    env.setdefault('PATSE_WHISPER_DIR','/run/user/1000/multispeaker_full_whisper_control')
    child=subprocess.Popen(['.venv/bin/python','-u','-m','experiments.replay_asr_worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
    examples={min(key for key,rows in grouped.items() if rows[0]['location']==loc) for loc in {r['location'] for r in allrows}}
    try:
        identity=json.loads(child.stdout.readline())
        if identity['checkpoint']!='69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1':raise ValueError('Unexpected ASR checkpoint')
        order=sorted(grouped,key=lambda k:(grouped[k][0]['session_key'],grouped[k][0]['location']))
        pending=[]
        for k in order:
            out=dest/(Path(k).stem+'.json')
            if out.exists():
                item=json.loads(out.read_text())
                if item['protocol_sha256']!=digest(frozen) or item['input_sha256']!=index[k]:
                    raise ValueError('Conflicting completed scene')
            else:pending.append(k)
        with ThreadPoolExecutor(2) as pool,tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            queue={}
            for i,k in enumerate(pending):
                for j in range(i,min(i+2,len(pending))):
                    if j not in queue:queue[j]=pool.submit(audio,pending[j],index)
                mix=queue.pop(i).result()
                if mix.ndim!=2 or mix.shape[1]!=4 or lock['file_map'][k]!=index[k]:raise ValueError('Invalid test array')
                row=grouped[k][0];loc=row['location']
                paths={'raw':str(Path(tmp)/'raw.wav')};sf.write(paths['raw'],mix[:,0],16000,subtype='FLOAT')
                target_runs={}
                for t in grouped[k]:
                    slot=t['speaker_id']
                    delays=torch.tensor(steering[loc,slot]['pair_delay_samples'],dtype=torch.float32)
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
                    y,chunks=extract(model,mix,delays,freq)
                    seconds=time.perf_counter()-start
                    paths[slot]=str(Path(tmp)/(slot+'.wav'))
                    sf.write(paths[slot],y,16000,subtype='FLOAT')
                    target_runs[slot]=dict(seconds=seconds,peak_bytes=torch.cuda.max_memory_allocated(),
                            sha256=digest(paths[slot]),windows=len(chunks['chunks']),input_samples=len(mix))
                child.stdin.write(json.dumps(paths)+'\n');child.stdin.flush();asr=json.loads(child.stdout.readline())
                for slot,path in paths.items():
                    if asr[slot]['input_sha256']!=digest(path):raise ValueError('ASR waveform provenance mismatch')
                    if k in examples:
                        eg=ROOT/'examples'/loc;eg.mkdir(exist_ok=True,parents=True);shutil.copyfile(path,eg/(slot+'.wav'))
                receipt=dict(session=row['session_key'],location=loc,recorded_path=k,input_sha256=index[k],
                    protocol_sha256=digest(frozen),duration=len(mix)/16000,asr=asr,targets=target_runs)
                out=dest/(Path(k).stem+'.json');temp=out.with_suffix('.tmp')
                temp.write_text(json.dumps(receipt)+'\n');temp.replace(out)
                print(row['session_key'],loc,'finished',len(list(dest.glob('*.json'))),flush=True)
    finally:
        child.stdin.close()
        if child.wait()!=0:raise RuntimeError('Dedicated ASR process failed')
    (ROOT/'inference_complete.json').write_text(json.dumps(dict(recordings=len(grouped),targets=616,
        protocol_sha256=digest(frozen)),indent=2)+'\n')


if __name__=='__main__':main()
