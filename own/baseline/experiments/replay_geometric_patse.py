"""Eq. 7 on original LibriReplay audio using the manufacturer PCB and independently fitted pose."""
import argparse
import csv
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
from baselines.patse.model import phases_from_geometry
from baselines.patse.session_inference import extract_session
from baselines.patse.supervised_inference import load_supervised
from evaluation.io import digest
from experiments.replay_phase_calibration import CSV,ROOT as EMPIRICAL,assets,audio
from experiments.replay_array_pose import OUT as POSE

OUT=Path('results/metrics/patse_replay_geometric')
CK=Path('results/metrics/patse_paired_room_supervision/best.pt')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--first-dialogue',action='store_true')
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--selection',type=Path,help='Development selection receipt with weight path and SHA-256')
    p.add_argument('--output',type=Path,help='Fresh directory when replaying a development-selected checkpoint')
    args=p.parse_args()
    if bool(args.selection) != bool(args.output):
        p.error('Supply both --selection and --output')
    checkpoint=CK
    if args.selection:
        selected=json.loads(args.selection.read_text())
        checkpoint=Path(selected['weight'])
        if digest(checkpoint)!=selected['sha256']:
            raise ValueError('Development-selected weight differs from its receipt')
    root=args.output or OUT/('first_dialogue' if args.first_dialogue else 'heldout')
    root.mkdir(parents=True,exist_ok=True)
    plan=json.loads((EMPIRICAL/'protocol.json').read_text())
    pose=json.loads((POSE/'summary.json').read_text())
    if not pose['accepted'] or digest(CK)!=plan['checkpoint_sha256']:
        raise ValueError('Unverified pose or supervised checkpoint')
    ids=plan['evaluation'][:1] if args.first_dialogue else plan['evaluation']
    rows={}
    for row in csv.DictReader(CSV.open()):
        if row['session_key'] in ids:rows.setdefault(row['recorded_path'],[]).append(row)
    spec=dict(dataset_revision=plan['dataset_revision'],cohort=ids,selection='Original frozen speaker-disjoint dialogue order. First dialogue: all four public physical placements.',
              pose_sha256=digest(POSE/'summary.json'),checkpoint_sha256=digest(checkpoint),seed=2026,device=args.device,
              angle='Target direction from the published location tuple, xy=(cos(theta),sin(theta)). Factory physical positions expressed in the estimated corpus frame. Compute Eq.7 directly at each TIGER analysis frequency.',
              source_sha256=digest(__file__),scope='Original-domain geometric target conditioning. Locally trained 28-update pilot. Calibration estimates recording pose; the paper-trained checkpoint and surveyed fixture orientation are unavailable.')
    if args.selection:
        spec.update(selection_sha256=digest(args.selection),scope='Original-domain transfer with a development-selected local checkpoint and fitted recording pose.')
    lock=root/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=spec:raise ValueError('Geometric transfer protocol changed')
    lock.write_text(json.dumps(spec,indent=2)+'\n')
    torch.set_num_threads(3);torch.manual_seed(2026)
    device=torch.device(args.device)
    model,_=load_supervised(checkpoint,args.device)
    freq=torch.arange(model.win//2+1,device=device)*16000/model.win
    points=np.array(pose['best']['positions_m'])
    xyz=torch.tensor(np.column_stack((points,np.zeros(4))),device=device,dtype=torch.float32)[None]
    index=assets()
    count=0
    for path,targets in sorted(rows.items()):
        folder=root/Path(path).stem
        folder.mkdir(exist_ok=True)
        receipt=folder/'complete.json'
        if receipt.exists():
            old=json.loads(receipt.read_text())
            if old['protocol_sha256']!=digest(lock):raise ValueError('Mismatched geometric output')
            count+=len(old['targets']);continue
        mixture=audio(path,index)
        if index[path]!=plan['file_map'][path]:raise ValueError('Changed physical replay')
        x=torch.from_numpy(mixture.T.copy()).to(device)
        records=[]
        for row in targets:
            theta=np.deg2rad(float(row['location'].replace('doa_','').split('-')[int(row['speaker_id'][3:])]))
            unit=torch.tensor([[np.cos(theta),np.sin(theta),0]],device=device,dtype=torch.float32)
            phase=phases_from_geometry(xyz,unit,freq,343.)
            if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            with torch.inference_mode():estimate,chunks=extract_session(model,x,phase,seam_policy='midpoint_cut_with_zero_tail_padding')
            y=estimate[0].cpu().numpy()
            seconds=time.perf_counter()-start
            output=folder/(row['speaker_id']+'.wav')
            sf.write(output,y,16000,subtype='FLOAT')
            records.append(dict(slot=row['speaker_id'],clean_path=row['clean_path'],nominal_deg=float(np.rad2deg(theta)),
                seconds=seconds,windows=len(chunks['chunks']),samples=len(y),sha256=digest(output),
                peak_gpu_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None))
        obj=dict(session=targets[0]['session_key'],location=targets[0]['location'],source_path=path,
                 input_sha256=index[path],targets=records,protocol_sha256=digest(lock))
        temp=receipt.with_suffix('.tmp');temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(receipt)
        count+=len(records);print(path,count,flush=True)
    (root/'inference_complete.json').write_text(json.dumps(dict(recordings=len(rows),target_streams=count,protocol_sha256=digest(lock)),indent=2)+'\n')


if __name__=='__main__':main()
