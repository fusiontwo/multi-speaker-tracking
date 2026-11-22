"""Strict native milestone to two continuous, identity-unordered SpatialNet waveforms."""
import argparse
import json
from pathlib import Path
import soundfile as sf
import torch

from baselines.spatialnet.system import SpatialSystem
from baselines.spatialnet.continuous import stitch
from evaluation.io import digest


def load(milestone, device):
    proof=json.loads(milestone.read_text())
    ck=Path(proof['checkpoint'])
    proto=milestone.parent/'protocol.json'
    if digest(ck)!=proof['checkpoint_sha256'] or digest(proto)!=proof['protocol_sha256']:
        raise ValueError('Invalid milestone or training config fingerprint')
    saved=torch.load(ck,map_location='cpu',weights_only=True)
    if saved['updates']!=proof['updates'] or saved['protocol_sha256']!=digest(proto):
        raise ValueError('Checkpoint belongs to a different optimizer run')
    model=SpatialSystem(json.loads(proto.read_text())['config'])
    model.load_state_dict(saved['state_dict'],strict=True)
    return model.to(device).eval(),proof


def extract(model, wave, sr, device):
    if sr!=16000 or wave.ndim!=2 or wave.shape[1]!=7:raise ValueError('Expected 16 kHz native seven-channel LibriCSS clock')
    with torch.inference_mode():
        y,chunks=stitch(torch.from_numpy(wave.T.copy()).to(device),model,sample_rate=sr)
    if y.shape!=(2,len(wave)) or not torch.isfinite(y).all():raise ValueError('Incomplete waveform pair')
    return y.cpu().numpy(),chunks


def main():
    p=argparse.ArgumentParser();p.add_argument('--milestone',required=True,type=Path)
    p.add_argument('--input',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--device',default='cuda')
    a=p.parse_args();model,proof=load(a.milestone,a.device);wave,sr=sf.read(a.input,always_2d=True,dtype='float32')
    y,chunks=extract(model,wave,sr,a.device);a.output.mkdir(parents=True,exist_ok=False)
    for k,v in enumerate(y):sf.write(a.output/f'stream_{k}.wav',v,sr,subtype='FLOAT')
    (a.output/'inference.json').write_text(json.dumps(dict(milestone=proof,input_sha256=digest(a.input),chunks=chunks,
        outputs=[digest(a.output/f'stream_{k}.wav') for k in range(2)]),indent=2)+'\n')


if __name__=='__main__':main()
