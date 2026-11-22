"""Render the exact original classifier inputs again and verify every PCM sample."""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from baselines.spatialnet.continuous import stitch
from baselines.spatialnet.system import SpatialSystem
from evaluation.io import digest, read_jsonl


def main(folder,dest):
    source=Path('results/metrics/spatialnet_thousand_updates_libricss')
    import json
    protocol=json.loads((source/'protocol.json').read_text())
    if digest(source/'model.pt')!=protocol['weights']:raise ValueError('Changed separator')
    cfg=torch.load(source/'model.pt',weights_only=True,map_location='cpu')
    model=SpatialSystem(cfg['config']);model.load_state_dict(cfg['state_dict'],strict=True)
    torch.manual_seed(2026);torch.set_num_threads(2);model.cuda().eval()
    files={r['utterance_id']:r for r in read_jsonl('results/metrics/libricss_original_asr_test/inputs.jsonl')}
    for row in read_jsonl(folder/'separation.jsonl'):
        key=row['utterance_id'];p=files[key]['path']
        if digest(p)!=row['input_sha256']:raise ValueError('Changed input waveform')
        wave,rate=sf.read(p,dtype='float32',always_2d=True)
        if rate!=16000 or wave.shape!=(row['samples'],7):raise ValueError('Changed release clock/channels')
        with torch.inference_mode():vectors,_=stitch(torch.from_numpy(wave.T).cuda(),model,sample_rate=rate)
        pcm=vectors.cpu().numpy().astype('<f4',copy=False)
        hashes=[hashlib.sha256(stream.tobytes()).hexdigest() for stream in pcm]
        if hashes!=row['output_sha256']:raise ValueError('Original decoder PCM differs on '+key)
        np.save(dest/(key+'.npy'),pcm,allow_pickle=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path);parser.add_argument('dest',type=Path)
    args=parser.parse_args();main(args.folder,args.dest)
