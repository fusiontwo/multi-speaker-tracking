"""Compare the released streaming RTTM and frontend against the two-example native run."""
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np
import soundfile as sf
import torch
import yaml

from lseend_ami import BASE,ROOT,SOURCE
from datasets.feature import extract_fbank, splice, stft, transform
from train.utils.make_rttm import make_rttm


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    proof=json.loads((BASE/'evidence/inputs/lseend-simulation-two-examples.json').read_bytes())
    native=ROOT/'outputs'/proof['runs'][0]['folder']
    assert sha((native/'score.json').read_bytes())==proof['runs'][0]['score_sha256']
    prior=json.loads((BASE/'evidence/inputs/lseend-release-example-stft-padding.json').read_bytes())
    cfg=yaml.safe_load((native/'evaluation.yaml').read_bytes())['data']
    options=dict(context_size=cfg['context_recp'],frame_size=cfg['feat']['win_length'],frame_shift=cfg['feat']['hop_length'],
                 input_transform=cfg['feat_type'],subsampling=cfg['subsampling'])
    result={}
    for row in proof['records']:
        uid=row['uid']
        wave=ROOT/'src/lseend'/row['audio']
        pcm,sr=sf.read(wave,dtype='int16')
        assert sr==8000 and sha(wave.read_bytes())==row['audio_sha256']
        features=native/(uid+'.features.npy')
        assert sha(features.read_bytes())==row['features_sha256']
        seen=np.load(features,allow_pickle=False)
        full=extract_fbank(str(wave),**options).numpy()
        # The Kaldi reader requests a whole number of subsampled frames (100 ms).
        stop=int(len(pcm)/options['frame_shift']/options['subsampling'])*options['frame_shift']*options['subsampling']
        with tempfile.TemporaryDirectory() as temp:
            crop=Path(temp)/'prefix.wav'
            sf.write(crop,pcm[:stop],sr,subtype='PCM_16')
            assert np.array_equal(sf.read(crop,dtype='int16')[0],pcm[:stop])
            clipped=extract_fbank(str(crop),**options).numpy()
        assert clipped.shape==seen.shape
        changed=np.flatnonzero(np.any(seen!=full[:len(seen)],axis=1))
        data=dict(raw_samples=len(pcm),native_reader_samples=stop,removed_tail_samples=len(pcm)-stop,
                  full_frames=len(full),native_frames=len(seen),native_mismatched_features_against_clipped=int(np.count_nonzero(seen!=clipped)),
                  full_feature_sha256=sha(full.tobytes()),clipped_feature_sha256=sha(clipped.tobytes()),
                  native_feature_sha256=sha(seen.tobytes()),changed_common_frames=len(changed),
                  changed_common_indices_sha256=sha(changed.astype('<i8').tobytes()))
        # Normal-file Kaldi inputs use SoundFile's float64 default. The streaming reader asks for float32.
        precision_controls={}
        for name,stop_at in [('full',len(pcm)),('clipped',stop)]:
            signal,rate=sf.read(wave,stop=stop_at,dtype='float64')
            assert rate==sr and np.array_equal(signal,pcm[:stop_at].astype('float64')/32768)
            spectra=stft(signal,options['frame_size'],options['frame_shift'])
            transformed=transform(spectra,options['input_transform'])
            f64=splice(transformed,options['context_size'])[::options['subsampling']].astype('float32')
            precision_controls[name]=dict(feature_sha256=sha(f64.tobytes()),frames=len(f64),
                unequal_common_features=int(np.count_nonzero(seen!=f64[:len(seen)])))
        assert precision_controls['clipped']['feature_sha256']==data['native_feature_sha256']
        data['kaldi_float64_controls']=precision_controls
        if wave.stem=='mix_0000176':
            expected=SOURCE/'test_samples/streaming_predicted.rttm'
            assert sha(expected.read_bytes())==prior['author_prediction_sha256']
            assert data['full_feature_sha256']==prior['feature_sha256']['constant']
            with h5py.File(native/(uid+'.h5')) as h:
                probs=h['T_hat'][:]
            assert sha(probs.tobytes())==row['posterior_sha256']
            tracks=make_rttm(wave.stem,torch.from_numpy(probs),frame_shift=options['frame_shift'],
                             subsampling=options['subsampling'],sampling_rate=sr)
            decoded=''.join(line+'\n' for segments in tracks.values() for line in segments)
            reference=expected.read_text()
            def mask(rttm,frames):
                out=np.zeros((frames,probs.shape[1]),dtype=bool)
                for line in rttm.splitlines():
                    fields=line.split()
                    start,duration=Decimal(fields[3])*10,Decimal(fields[4])*10
                    assert start==int(start) and duration==int(duration) and start+duration<=frames
                    out[int(start):int(start+duration),int(fields[7].rsplit('_',1)[-1])]=True
                return out
            current=mask(decoded,len(seen))
            gold=mask(reference,len(full))
            assert np.array_equal(current,gold[:len(current)])
            data.update(common_speaker_frame_decisions=current.size,changed_common_decisions=int(np.sum(current!=gold[:len(current)])),
                        golden_tail_active_speakers=np.argwhere(gold[len(current):]).tolist())
            data.update(native_rttm_sha256=sha(decoded.encode()),author_streaming_rttm_sha256=sha(expected.read_bytes()),
                        same_rttm=decoded==reference,native_segments=len(decoded.splitlines()),author_segments=len(reference.splitlines()),
                        native_only=sorted(set(decoded.splitlines())-set(reference.splitlines())),
                        author_only=sorted(set(reference.splitlines())-set(decoded.splitlines())))
        result[wave.stem]=data
    dst=BASE/'evidence/inputs/lseend-simulation-published-boundaries.json'
    dst.write_text(json.dumps(result,indent=2)+'\n')
    for uid,r in result.items():
        print(uid,r['removed_tail_samples'],r['changed_common_frames'],r.get('same_rttm'),flush=True)

if __name__=='__main__':
    main()
