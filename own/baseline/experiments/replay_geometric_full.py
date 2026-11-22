"""Score the registered speaker-disjoint replay cohort with physical Eq. 7 steering and Large-v3."""
import csv
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import soundfile as sf
import torch

from baselines.patse.model import phases_from_geometry
from baselines.patse.session_inference import extract_session
from baselines.patse.supervised_inference import load_supervised
from evaluation.io import digest
from experiments.replay_geometric_patse import CK,EMPIRICAL,POSE
from experiments.replay_phase_calibration import CSV,assets,audio

OUT=Path('results/metrics/patse_replay_geometric/full_streamed')
TRAINED=Path('results/metrics/patse_full_dialogue_recovery')
TRAINED_OUT=Path('results/metrics/patse_full_dialogue_replay')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--completed-room-pass',action='store_true')
    trained=parser.parse_args().completed_room_pass
    out=TRAINED_OUT if trained else OUT
    ck=TRAINED/'best.pt' if trained else CK
    out.mkdir(parents=True,exist_ok=True)
    empirical=json.loads((EMPIRICAL/'inference_complete.json').read_text())
    if (empirical['recordings'],empirical['targets'])!=(260,616):raise ValueError('Complete matched raw/microphone control required')
    plan=json.loads((EMPIRICAL/'protocol.json').read_text())
    pose=json.loads((POSE/'summary.json').read_text())
    if not pose['accepted'] or digest(CK)!=plan['checkpoint_sha256']:raise ValueError('Unverified geometric conditioning')
    if trained:
        training=json.loads((TRAINED/'completion.json').read_text())
        if (training['completed_room_passes'],training['training_rooms'],training['dev_rooms'])!=(3360,3000,360) or digest(ck)!=training['checkpoint_sha256']:
            raise ValueError('Requires the development-selected checkpoint from the completed room pass')
    cohort={}
    for row in csv.DictReader(CSV.open()):
        if row['session_key'] in plan['evaluation']:cohort.setdefault(row['recorded_path'],[]).append(row)
    if len(cohort)!=260 or sum(map(len,cohort.values()))!=616:raise ValueError('Unexpected full original-domain cohort')
    env=dict(os.environ)
    nvidia=Path('/home/yereum/miniconda3/envs/dv/lib/python3.11/site-packages/nvidia')
    env['LD_LIBRARY_PATH']=os.pathsep.join([str(nvidia/'cublas/lib'),str(nvidia/'cudnn/lib'),env.get('LD_LIBRARY_PATH','')])
    env.setdefault('PATSE_WHISPER_DIR','/run/user/1000/multispeaker_full_whisper_control')
    torch.manual_seed(2026);torch.set_num_threads(2)
    model,_=load_supervised(ck,'cuda')
    freq=torch.arange(model.win//2+1,device='cuda')*16000/model.win
    pts=np.asarray(pose['best']['positions_m'])
    xyz=torch.tensor(np.column_stack([pts,np.zeros(4)]),device='cuda',dtype=torch.float32)[None]
    index=assets()
    protocol=dict(seed=2026,checkpoint_sha256=digest(ck),fitted_geometry_sha256=digest(POSE/'summary.json'),
        cohort_sha256=digest(EMPIRICAL/'protocol.json'),asr_config_sha256=digest('configs/patse_asr.json'),
        asr_reader_sha256=digest('baselines/patse/transcribe.py'),extraction_sha256=digest('baselines/patse/session_inference.py'),
        runner_sha256=digest(__file__),scope='Full four-channel Eq. 7 using independently fitted board pose and published target angles. Fixed 28-update local model. Reference microphone transcript reused byte-for-byte from matched empirical experiment. No scoring references enter extraction or ASR.')
    if trained:
        protocol.update(scope='One complete locally reconstructed 50 h/6 h room pass. Native four-channel Eq. 7, independently fitted pose, known target directions and frozen Large-v3. Control transcripts reuse the same recording and recognizer.',
                        training_receipt=digest(TRAINED/'completion.json'),training_protocol=digest(TRAINED/'protocol.json'))
    lock=out/'inference_protocol.json'
    if not trained and lock.exists() and (out/'inference_complete.json').exists():
        old=json.loads(lock.read_text())
        original_runner='786ada9134ef5a7e2bcfa5c3260195ddbcf11745c088be11af493a6bbe3c6a9f'
        if old=={**protocol,'runner_sha256':original_runner} and json.loads((out/'inference_complete.json').read_text())['protocol_sha256']==digest(lock):
            recordings=[json.loads(p.read_text()) for p in (out/'recordings').glob('*.json')]
            if len(recordings)==len(cohort) and all(r['input_sha256']==index[r['recorded_path']] and r['protocol_sha256']==digest(lock) and set(r['targets'])=={v['speaker_id'] for v in cohort[r['recorded_path']]} for r in recordings):
                return
            raise ValueError('Previously completed pilot evidence changed')
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError('Cannot mix protocol versions')
    lock.write_text(json.dumps(protocol,indent=2)+'\n')
    dest=out/'recordings';dest.mkdir(exist_ok=True)
    child=subprocess.Popen(['.venv/bin/python','-u','-m','experiments.replay_asr_worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
    try:
        identity=json.loads(child.stdout.readline())
        if identity['checkpoint']!='69f74147e3334731bc3a76048724833325d2ec74642fb52620eda87352e3d4f1':raise ValueError('Whisper model mismatch')
        with tempfile.TemporaryDirectory(dir=out) as cache:
            for key,rows in sorted(cohort.items(),key=lambda pair:(pair[1][0]['session_key'],pair[1][0]['location'])):
                dst=dest/(Path(key).stem+'.json')
                if dst.exists():
                    r=json.loads(dst.read_text())
                    if r['protocol_sha256']!=digest(lock) or r['input_sha256']!=index[key]:raise ValueError('Incompatible geometric inference')
                    continue
                prior_path=EMPIRICAL/'recordings'/dst.name
                prior=json.loads(prior_path.read_text())
                if (prior['protocol_sha256']!=digest(EMPIRICAL/'inference_protocol.json') or
                        prior['input_sha256']!=index[key] or index[key]!=plan['file_map'][key]):
                    raise ValueError('Mismatched empirical raw control')
                wav=audio(key,index);x=torch.from_numpy(wav.T.copy()).cuda()
                info=rows[0];loc=info['location'];angles=list(map(int,loc.removeprefix('doa_').split('-')))
                paths={};records={}
                for t in rows:
                    slot=t['speaker_id'];angle=np.deg2rad(angles[int(slot[3:])])
                    unit=torch.tensor([[np.cos(angle),np.sin(angle),0.]],dtype=torch.float32,device='cuda')
                    phase=phases_from_geometry(xyz,unit,freq,343.)
                    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
                    with torch.inference_mode():y,chunks=extract_session(model,x,phase,seam_policy='midpoint_cut_with_zero_tail_padding')
                    sample=y[0].cpu().numpy()
                    elapsed=time.perf_counter()-tick
                    if len(sample)!=len(wav) or not np.isfinite(sample).all():raise ValueError('Unaligned target estimate')
                    path=Path(cache)/(slot+'.wav');sf.write(path,sample,16000,subtype='FLOAT');paths[slot]=str(path)
                    records[slot]=dict(seconds=elapsed,windows=len(chunks['chunks']),input_samples=len(wav),
                        peak_bytes=torch.cuda.max_memory_allocated(),sha256=digest(path))
                child.stdin.write(json.dumps(paths)+'\n');child.stdin.flush();asr=json.loads(child.stdout.readline())
                if any(h['input_sha256']!=records[k]['sha256'] for k,h in asr.items()) or set(asr)!=set(records):raise ValueError('Geometric transcript provenance mismatch')
                asr['raw']=prior['asr']['raw']
                result=dict(session=info['session_key'],location=loc,recorded_path=key,input_sha256=index[key],duration=len(wav)/16000,
                    raw_receipt_sha256=digest(prior_path),protocol_sha256=digest(lock),targets=records,asr=asr)
                tmp=dst.with_suffix('.tmp');tmp.write_text(json.dumps(result)+'\n');tmp.replace(dst)
                print(dst.stem,len(list(dest.glob('*.json'))),flush=True)
    finally:
        child.stdin.close();child.wait()
    if child.returncode!=0 or len(list(dest.glob('*.json')))!=260:raise ValueError('Incomplete physical replay inference')
    (out/'inference_complete.json').write_text(json.dumps(dict(recordings=260,targets=616,protocol_sha256=digest(lock)),indent=2)+'\n')


if __name__=='__main__':main()
