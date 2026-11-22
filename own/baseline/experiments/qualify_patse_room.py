"""Run a signed room-trained PATSE checkpoint with the pre-existing LOCATA target and delay protocol."""
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly
from baselines.patse.export_room_checkpoint import export
from baselines.patse.supervised_inference import load_supervised
from baselines.patse.model import phases_from_geometry
from baselines.patse.session_inference import extract_session
from evaluation.io import digest,read_jsonl
from evaluation.locata import table
from experiments.locata_recovery_analysis import shifted,estoi
from experiments.figures import ci
from scripts.serial_experiments import save

ROOT=Path('results/metrics/baseline_qualification/patse')
SOURCE=Path('results/metrics/patse_full_dialogue_recovery')
PILOT=Path('results/tables/locata_paired_extractors.csv')
COHORT=Path('results/metrics/locata_arraydps/sessions.jsonl')


def main():
    ROOT.mkdir(exist_ok=True,parents=True)
    target=ROOT/'room_71.pt';receipt=ROOT/'export.json'
    if not receipt.exists():
        proof=export(SOURCE/'milestone_71.pt',SOURCE/'protocol.json',SOURCE/'milestone_71.json',target)
        save(receipt,proof)
    if json.loads(receipt.read_text())['checkpoint_sha256']!=digest(target):raise ValueError('Weights changed')
    model,_=load_supervised(target,'cuda')
    weights=digest(target)
    old=pd.read_csv(PILOT,dtype={'speaker':str}).set_index(['session','speaker'])
    freq=torch.arange(model.win//2+1,device='cuda')*16000/model.win
    rows=[]
    for scene in read_jsonl(COHORT):
        out=ROOT/scene['session'];out.mkdir(exist_ok=True)
        wav=Path(scene['recordings'][0]['audio_paths'][0])
        if digest(wav)!=scene['audio_sha256']:raise ValueError('Changed input')
        wave,sr=sf.read(wav,dtype='float32',always_2d=True)
        if sr!=48000 or wave.shape[1]!=12:raise ValueError('LOCATA array mismatch')
        x=torch.from_numpy(resample_poly(wave[:,:4],1,3,axis=0).T.copy()).cuda()
        mic=table(wav.parent/'position_array_benchmark2.txt')[[f'mic{i}_{a}' for i in range(1,5) for a in 'xyz']].to_numpy().reshape(-1,4,3)
        np.testing.assert_allclose(mic-mic[0],0,atol=1e-9)
        m=torch.as_tensor(mic[0],dtype=torch.float32,device='cuda')[None]
        for label in sorted(wav.parent.glob('position_source_*.txt')):
            spk=label.stem.removeprefix('position_source_')
            prior=old.loc[(scene['session'],spk),:]
            xyz=table(label)[list('xyz')].to_numpy();np.testing.assert_allclose(xyz-xyz[0],0,atol=1e-9)
            direction=xyz[0]-mic[0].mean(0);direction/=np.linalg.norm(direction)
            output=out/(spk+'.wav');result=out/(spk+'.json')
            if result.exists():
                row=json.loads(result.read_text())
                if row['wave_sha256']!=digest(output) or row['weights_sha256']!=weights:raise ValueError('Changed saved inference')
            else:
                torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();start=perf_counter()
                phase=phases_from_geometry(m,torch.as_tensor(direction,dtype=torch.float32,device='cuda')[None],freq,343.)
                y,chunks=extract_session(model,x,phase,seam_policy='midpoint_cut_with_zero_tail_padding')
                pred=y[0].cpu().numpy()
                if len(pred)!=x.shape[1] or not np.isfinite(pred).all():raise ValueError('Invalid real waveform')
                elapsed=perf_counter()-start
                sf.write(output,pred,16000,subtype='FLOAT')
                dry,rate=sf.read(wav.parent/f'audio_source_{spk}.wav')
                if rate!=48000:raise ValueError('Changed source clock')
                score=estoi(shifted(dry,int(prior.delay_samples)),resample_poly(pred,1,2))
                row=dict(session=scene['session'],speaker=spk,split=prior['split'],raw=float(prior.raw),pilot=float(prior.patse),
                    room71=score,gain=score-float(prior.raw),gain_vs_pilot=score-float(prior.patse),
                    input_sha256=scene['audio_sha256'],weights_sha256=weights,wave_sha256=digest(output),
                    gpu_peak_bytes=torch.cuda.max_memory_allocated(),seconds=elapsed)
                save(result,row)
            rows.append(row)
    df=pd.DataFrame(rows);df.to_csv(ROOT/'targets.csv',index=False)
    if len(df)!=len(old) or df.duplicated(['session','speaker']).any():raise ValueError('Incomplete target roster')
    result={}
    for split,g in df.groupby('split'):
        result[split]=dict(scenes=g.session.nunique(),targets=len(g),improved_over_raw=int((g.gain>0).sum()),
                           **{k:list(ci(g,k,'session')) for k in ('raw','pilot','room71','gain','gain_vs_pilot')})
    save(ROOT/'summary.json',dict(scores=result,cohort_sha256=digest(COHORT),pilot_sha256=digest(PILOT),
        target_sha256=digest(ROOT/'targets.csv'),checkpoint_sha256=weights,scope='Pre-existing 15 real static LOCATA meetings; oracle measured directions and fixed source delay, distinct development and evaluation. Intervals resample recordings. No weight selection on these evaluation targets.'))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
