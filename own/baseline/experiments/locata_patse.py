"""Transfer the actual paired-room checkpoint to all static multi-source LOCATA scenes."""
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly
from evaluation.io import digest,read_jsonl
from evaluation.locata import table
from baselines.patse.model import phases_from_geometry
from baselines.patse.supervised_inference import load_supervised
from baselines.patse.session_inference import extract_session

ROOT=Path('results/metrics/locata_patse_paired_room')
CK=Path('results/metrics/patse_paired_room_supervision')
COHORT=Path('results/metrics/locata_arraydps/sessions.jsonl')


def main():
    ROOT.mkdir(exist_ok=True)
    checkpoint=CK/'best.pt'
    if digest(checkpoint)!=json.loads((CK/'completion.json').read_text())['checkpoint_sha256']:
        raise ValueError('Local training receipt and weights differ')
    scenes=read_jsonl(COHORT)
    if len(scenes)!=15:raise ValueError('Incomplete source inventory')
    protocol=dict(checkpoint_sha256=digest(checkpoint),train_protocol_sha256=digest(CK/'protocol.json'),cohort=digest(COHORT),
        channels=[0,1,2,3],conditioning='Oracle static target directions and measured microphone positions, fixed IDs.',
        reconstruction='Joint scipy polyphase 48 to 16 kHz, original four channels in order, 4 s windows, 2 s hop, midpoint cuts.',
        speed_m_s=343.,metric='Use the existing locked LOCATA source VAD registration and eSTOI at 8 kHz. First pilot checkpoint selected on synthetic validation; same scenes and raw reference microphone as the ArrayDPS transfer.',
        waveform_code=digest(__file__),purpose='Out-of-domain evaluation of a limited 28-update supervised checkpoint.')
    lock=ROOT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=protocol:raise ValueError('Protocol changed')
    lock.write_text(json.dumps(protocol,indent=2)+'\n')
    tick=time.perf_counter()
    model,_=load_supervised(checkpoint,'cuda')
    torch.cuda.synchronize();load_seconds=time.perf_counter()-tick
    freq=torch.arange(model.win//2+1,device='cuda')*16000/model.win
    for scene in scenes:
        out=ROOT/scene['session'];out.mkdir(exist_ok=True)
        if (out/'complete.json').exists():continue
        wav=Path(scene['recordings'][0]['audio_paths'][0])
        if digest(wav)!=scene['audio_sha256']:raise ValueError('Original array changed')
        start=time.perf_counter()
        a,sr=sf.read(wav,dtype='float32',always_2d=True)
        if sr!=48000 or a.shape[1]!=12:raise ValueError('Unexpected LOCATA audio')
        x=torch.from_numpy(resample_poly(a[:,:4],1,3,axis=0).T.copy()).to('cuda')
        array=table(wav.parent/'position_array_benchmark2.txt')
        mic=array[[f'mic{i+1}_{j}' for i in range(4) for j in 'xyz']].to_numpy().reshape(-1,4,3)
        if not np.allclose(mic[0],mic,rtol=0,atol=1e-9):raise ValueError('Moving array')
        m=torch.tensor(mic[0],dtype=torch.float32,device='cuda')[None]
        queries=[]
        for source in sorted(wav.parent.glob('position_source_*.txt')):
            xyz=table(source)[['x','y','z']].to_numpy()
            if not np.allclose(xyz[0],xyz,rtol=0,atol=1e-9):raise ValueError('Moving source')
            unit=xyz[0]-mic[0].mean(0);unit=unit/np.linalg.norm(unit)
            queries.append((source.stem.removeprefix('position_source_'),unit))
        if len(queries)!=scene['oracle_count']:raise ValueError('Changed source labels')
        torch.cuda.synchronize();prep=time.perf_counter()-start
        results=[]
        for speaker,u in queries:
            torch.cuda.reset_peak_memory_stats();tick=time.perf_counter()
            phase=phases_from_geometry(m,torch.tensor(u,dtype=torch.float32,device='cuda')[None],freq,343.)
            y,chunks=extract_session(model,x,phase,seam_policy='midpoint_cut_with_zero_tail_padding')
            audio=y[0].cpu().numpy()
            seconds=time.perf_counter()-tick
            if len(audio)!=x.shape[1] or not np.isfinite(audio).all():raise ValueError('Incomplete extracted source')
            dest=out/(speaker+'.wav');sf.write(dest,audio,16000,subtype='FLOAT')
            results.append(dict(speaker=speaker,source_direction=u.tolist(),sha256=digest(dest),chunks=chunks,
                                seconds=seconds,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated()))
        (out/'complete.json').write_text(json.dumps(dict(targets=results,prep_seconds=prep,model_load_seconds=load_seconds,
              input_sha256=scene['audio_sha256'],protocol_sha256=digest(lock)),indent=2)+'\n')
        print(scene['session'],len(results),'complete',flush=True)


if __name__=='__main__':
    main()
