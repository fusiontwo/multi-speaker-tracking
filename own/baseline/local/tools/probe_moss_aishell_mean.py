"""Decode the same ten seconds of AISHELL-4 using the original reader and the older mix."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from probe_moss_generation import ReleaseDecoder, base, root, tensor_record


def main():
    evidence=base/'evidence/inputs'
    pilot=json.loads((evidence/'moss-aishell-eight-channel-reader-pilot.json').read_text())['rows'][0]
    raw=root/'data/aishell4/test/wav'/(pilot['recording']+'.flac')
    with raw.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==pilot['raw_sha256']
    decoder=ReleaseDecoder('cpu')
    outputs={}
    features={}
    with TemporaryDirectory(dir='/dev/shm') as tmp:
        clip=Path(tmp)/'original.flac'
        wav=Path(tmp)/'rendered.wav'
        pcm,rate=sf.read(raw,frames=160000,dtype='int16',always_2d=True)
        assert rate==16000 and pcm.shape==(160000,8)
        sf.write(clip,pcm,rate,subtype='PCM_16')
        assert np.array_equal(sf.read(clip,dtype='int16')[0],pcm)
        subprocess.run(['ffmpeg','-nostdin','-v','error','-i',clip,'-af','pan=mono|c0< c0+c1+c2+c3+c4+c5+c6+c7','-c:a','pcm_f32le',wav],check=True)
        mean=(pcm.sum(axis=1,dtype=np.int64)*(2.0**-18)).astype('<f4')
        rounded=sf.read(wav,dtype='float32')[0]
        assert np.array_equal(np.floor(mean.astype(np.float64)*32768+.5)/32768,rounded)
        for key,path,samples in [('rendered',wav,rounded),('original',clip,mean)]:
            generate=decoder.model.generate
            def capture(**inputs):
                features[key]=inputs['input_features'].detach().cpu().clone()
                return generate(**inputs)
            waveform=dict(frames=len(samples),f32le_sha256=hashlib.sha256(samples).hexdigest())
            with patch.object(decoder.model,'generate',capture):
                outputs[key]=decoder.transcribe(path,256,expected_waveform=waveform)
            assert outputs[key]['generation']['observed']['last_token_id'] in outputs[key]['generation']['observed']['eos_token_ids']
            outputs[key]['input_features']=tensor_record(features[key])
    delta=features['original']-features['rendered']
    result=dict(recording=pilot['recording'],original_sha256=pilot['raw_sha256'],start_frame=0,frames=len(mean),
                python=sys.executable,pcm_changed=int(np.count_nonzero(rounded!=mean)),
                feature_values=delta.numel(),feature_values_changed=int(torch.count_nonzero(delta)),
                feature_max_abs=float(delta.abs().max()),
                same_tokens=outputs['original']['generation']['observed']['generated_ids_i64le_sha256']==outputs['rendered']['generation']['observed']['generated_ids_i64le_sha256'],
                outputs=outputs)
    dest=evidence/'moss-aishell-eight-channel-decode-pilot.json'
    dest.with_suffix('.pending').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    dest.with_suffix('.pending').replace(dest)
    print(result['pcm_changed'],result['feature_values_changed'],result['feature_values'],result['same_tokens'])


if __name__=='__main__':
    main()
