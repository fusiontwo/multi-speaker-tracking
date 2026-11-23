"""One-second, block-end features from PCM. No diarization or annotation input."""
import argparse
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter

import kaldiio
import numpy as np
import soundfile as sf
import webrtcvad

from .common import MODEL, OUT, digest, read, save

BINS = Path('.kaldi/bin')
CONF = Path('vendor/espnet_libricss/conf/mfcc_hires.conf')
# Pass only audio paths to the feature extractor.
def extract(paths, scratch, ext):
    start = perf_counter()
    pcm = []
    for path in paths:
        wave, sr = sf.read(path, dtype='int16')
        assert sr == 16000 and wave.ndim == 1
        pcm.append(wave)
    pcm = np.stack(pcm, axis=-1)
    n = len(pcm)//16000
    vad = webrtcvad.Vad(2)
    activity, rank, spatial = [], [], []
    hann = np.hanning(512).astype('f')
    t_spatial = 0.
    with kaldiio.WriteHelper('ark:'+str(scratch/'wav.ark')) as write:
        for i in range(n):
            block = pcm[i*16000:(i+1)*16000]
            mono = np.ascontiguousarray(block[:,0])
            write(f'b{i:05d}', (16000,mono))
            activity.append(np.mean([vad.is_speech(fr.tobytes(),16000) for fr in mono.reshape(-1,320)]))
            tick = perf_counter()
            frames = np.lib.stride_tricks.sliding_window_view(block,512,axis=0)[::256]
            spec = np.fft.rfft(frames*hann,axis=-1).transpose(0,2,1)[:,4:100,:]
            phase = spec/(np.abs(spec)+1e-6)
            ipd = (phase[:,:,1:]*phase[:,:,:1].conj()).reshape(len(spec),12,8,-1).mean(axis=(0,2))
            spatial.append(np.r_[ipd.real.ravel(),ipd.imag.ravel()])
            # Per-frequency trace-normalized covariance. Rank can also reflect reverberation/noise.
            cov = np.einsum('tfc,tfd->fcd', spec.conj(),spec)
            eig = np.linalg.eigvalsh(cov)
            rank.append(np.median(eig[:,-2]/np.maximum(eig.sum(axis=1),1e-9)))
            t_spatial += perf_counter()-tick
    for cmd in [
        ['compute-mfcc-feats','--config='+str(CONF),'ark:'+str(scratch/'wav.ark'),'ark:'+str(scratch/'mfcc')],
        ['apply-cmvn-sliding','--norm-vars=false','--center=true','--cmn-window=300','ark:'+str(scratch/'mfcc'),'ark:'+str(scratch/'cmn')],
        ['nnet3-xvector-compute','--use-gpu=no','--min-chunk-size=20','--chunk-size=400',str(ext),'ark:'+str(scratch/'cmn'),'ark:'+str(scratch/'emb')]]:
        with (scratch/'kaldi.log').open('a') as log:
            subprocess.run([str(BINS/cmd[0]),*cmd[1:]], check=True, stdout=log, stderr=log)
    with kaldiio.ReadHelper('ark:'+str(scratch/'emb')) as reader:
        keyed = dict(reader)
    return dict(xvec=np.stack([keyed[f'b{i:05d}'] for i in range(n)]), ipd=np.asarray(spatial,'f'),
                vad=np.asarray(activity), rank=np.asarray(rank)), dict(blocks=n,elapsed_s=perf_counter()-start,spatial_s=t_spatial)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, required=True)
    args = p.parse_args()
    args.cache.mkdir(parents=True,exist_ok=True)
    records=[]
    with tempfile.TemporaryDirectory(dir='/dev/shm') as folder:
        scratch=Path(folder)
        ext=scratch/'extract.raw'
        subprocess.run([BINS/'nnet3-copy','--nnet-config='+str(MODEL/'extract.config'),MODEL/'final.raw',ext],check=True,stderr=subprocess.DEVNULL)
        for rec in read(OUT/'audio_cohort.json'):
            sid,name=rec['session'],rec['recording']
            assert rec['channels']==7 and len(rec['audio_paths'])==7
            with tempfile.TemporaryDirectory(dir=folder) as work:
                feats, meta = extract(rec['audio_paths'],Path(work),ext)
            np.savez(args.cache/(sid+'.npz'),**feats)
            records.append(dict(session=sid,recording=name,split=rec['split'],inputs=[digest(f) for f in rec['audio_paths']],**meta))
            print(sid,meta,flush=True)
    save(OUT/'feature_receipt.json',dict(xvector_sha256=digest(MODEL/'final.raw'),extract_config_sha256=digest(MODEL/'extract.config'),sources=records))


if __name__=='__main__':
    main()
