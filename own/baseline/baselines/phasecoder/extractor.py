"""Reusable 250 ms encoder and localization heads from the published PhaseCoder model."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

VENDOR=Path(__file__).resolve().parents[2]/'vendor/phasecoder'
WINDOWS={'paper_250ms':4000,'colab':(33-1)*128+256}
HEADS={'azimuth':38,'distance':13,'elevation':18,'embeddings':256}


class PhaseCoderExtractor:
    def __init__(self, checkpoint=VENDOR/'checkpoints/v1'):
        sys.path.insert(0,str(VENDOR))
        from .checkpoint_compat import load_published_ocdbt
        from phasecoder_jax import checkpoint_utils,phasecoder_model,utils
        self.model,self.loaded_leaves=load_published_ocdbt(checkpoint)
        self._step=checkpoint_utils.eval_step
        self._features=utils.get_mag_phase_features
        self._geometry=phasecoder_model.arbitrary_mic_geometry_embeddings
        h=hashlib.sha256()
        for p in sorted(Path(checkpoint).rglob('*')):
            if p.is_file():h.update(str(p.relative_to(checkpoint)).encode());h.update(p.read_bytes())
        self.checkpoint_sha256=h.hexdigest()

    def extract(self, waveform, sample_rate, positions_m, batch_size=8, framing="paper_250ms", geometry_layout="release"):
        if framing not in WINDOWS:raise ValueError("Unknown PhaseCoder framing profile")
        size=WINDOWS[framing]
        x=np.asarray(waveform);xyz=np.asarray(positions_m,dtype=float)
        if sample_rate!=16000 or x.ndim!=2 or len(x)<size or x.shape[1]<2:
            raise ValueError('Expected one complete window of 16 kHz multichannel PCM [samples,channels]')
        if not np.issubdtype(x.dtype,np.floating) or not np.isfinite(x).all():raise ValueError('Expected finite floating-point PCM')
        if xyz.shape!=(x.shape[1],3) or not np.isfinite(xyz).all():raise ValueError('Supply measured xyz metres for each channel in PCM order')
        if np.any(np.linalg.norm(xyz-xyz.mean(axis=0),axis=1)<1e-10):raise ValueError('Undefined published spherical encoding for a microphone at the centroid')
        if not isinstance(batch_size,int) or batch_size<1:raise ValueError('Positive integer batch size required')
        frames=len(x)//size
        if geometry_layout == "release":
            step = self._step
        elif geometry_layout == "paper_frame_major":
            from .frame_major import eval_step as step
        else:
            raise ValueError("Unknown PhaseCoder geometry layout")
        windows=x[:frames*size].astype('float32',copy=False).reshape(frames,size,x.shape[1])
        mpe=self._geometry(xyz)
        arrays={k:[] for k in HEADS}
        for lo in range(0,frames,batch_size):
            batch=windows[lo:lo+batch_size];n=len(batch)
            if n<batch_size:batch=np.pad(batch,((0,batch_size-n),(0,0),(0,0)))
            outs=step(self.model,self._features(batch),mpe)
            for (name,width),out in zip(HEADS.items(),outs,strict=True):
                a=np.asarray(out)[:n]
                if a.shape!=(n,width) or not np.isfinite(a).all():raise ValueError(f'Invalid {name} output')
                if name!='embeddings':np.testing.assert_allclose(a.sum(axis=1),1,atol=2e-5)
                arrays[name].append(a)
        return {**{k:np.concatenate(v) for k,v in arrays.items()},'start_sample':size*np.arange(frames),'unscored_tail_samples':len(x)%size}

def main():
    import soundfile as sf
    ap=argparse.ArgumentParser()
    for opt in ('audio','geometry','output'):ap.add_argument('--'+opt,type=Path,required=True)
    ap.add_argument('--framing',choices=list(WINDOWS),default='paper_250ms')
    ap.add_argument('--geometry-layout',choices=['release','paper_frame_major'],default='release')
    ap.add_argument('--batch-size',type=int,default=8);a=ap.parse_args()
    g=json.loads(a.geometry.read_text());wave,sr=sf.read(a.audio,dtype='float32',always_2d=True)
    if not g.get('source'):raise ValueError('Geometry source required')
    model=PhaseCoderExtractor()
    outputs=model.extract(wave,sr,g['positions_m'],a.batch_size,a.framing,a.geometry_layout)
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.open('xb') as f:np.savez_compressed(f,**outputs,framing=a.framing,geometry_layout=a.geometry_layout,checkpoint_sha256=model.checkpoint_sha256,geometry_source=g['source'],positions_m=g['positions_m'],input_sha256=hashlib.sha256(a.audio.read_bytes()).hexdigest())

if __name__=='__main__':main()
