"""Actual complete-recording chunk execution, not trained PATSE performance."""
import json
from pathlib import Path
import time

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
import torch

from evaluation.io import digest
from evaluation.locata import load_recording
from .model import ReconstructionConfig,phases_from_geometry,pretrained_backbone_model
from .session_inference import extract_session


def main():
    torch.manual_seed(2026);torch.set_num_threads(4)
    folder=Path('data_external/locata/dev/task1/recording2/benchmark2')
    out=Path('results/metrics/patse_session_validation');out.mkdir(parents=True,exist_ok=False)
    channels=[0,1,2,3]
    _,xyz,records,metadata=load_recording(folder,channels)
    native,rate=sf.read(folder/'audio_array_benchmark2.wav',dtype='float32',always_2d=True)
    assert rate==48000
    waveform=resample_poly(native[:,channels],1,3,axis=0)
    source=records[8]['sources'][0]
    az,el=np.deg2rad([source['azimuth_degrees'],source['elevation_degrees']])
    unit=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)],dtype='float32')
    model,backbone=pretrained_backbone_model(device='cuda',config=ReconstructionConfig())
    model.eval()
    frequencies=torch.arange(model.win//2+1,device='cuda')*model.sample_rate/model.win
    phase=phases_from_geometry(torch.tensor(xyz,dtype=torch.float32,device='cuda')[None],
        torch.tensor(unit,device='cuda')[None],frequencies,343.)
    tensor=torch.from_numpy(waveform.T.copy()).cuda()
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
    output,plan=extract_session(model,tensor,phase,seam_policy='midpoint_cut_with_zero_tail_padding')
    torch.cuda.synchronize();seconds=time.perf_counter()-begin
    assert output.shape==(1,len(waveform)) and torch.isfinite(output).all()
    sf.write(out/'output.wav',output[0].cpu().numpy(),16000,subtype='FLOAT')
    result=dict(status='completed_real_full_recording_chunk_software_validation',
        original_PATSE_reproduction_complete=False,trained_PATSE=False,dataset_metrics=None,
        input_samples=len(waveform),native_samples=len(native),original_channels=channels,sample_rate=16000,
        processing_seconds=seconds,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        cost_scope='shared GPU; chunk network/concatenation only, excludes loading/geometry/frontend/output',
        plan=plan,conditioning='oracle measured static-source direction at2.125s; fixed original target identity, no permutation matching',
        source=source,metadata=metadata,backbone=backbone,seed=2026,
        waveform_extent='entire original recording, including the tail excluded by250ms localization frames',
        unpublished_choices='midpoint overlap cut and right zero padding; original text only specifies permutation-free concatenation',
        input_sha256=digest(folder/'audio_array_benchmark2.wav'),output_sha256=digest(out/'output.wav'),
        source_hashes={p:digest(p) for p in ['baselines/patse/validate_session.py','baselines/patse/session_inference.py','baselines/patse/model.py']})
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)


if __name__=='__main__':main()
