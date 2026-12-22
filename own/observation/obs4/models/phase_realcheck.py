"""Compare whole raw-audio path in 16-channel UMA windows across torch and JAX."""
from pathlib import Path
import sys
import numpy as np


def main(mode):
    if mode=="extract":
        from models.phase_a1 import capture,block,UMA
        from models.phase import PhaseCoder
        wavs=capture()
        ends=5120*np.array([50,1396,2750,4140,5510,6821,8010,8500])
        x=np.stack([block(wavs,e) for e in ends])
        model=PhaseCoder()
        p=np.concatenate([model(a[None],UMA)["az"].numpy() for a in x])
        np.savez("logs/phase_realcheck.npz",pcm=x,xyz=UMA,ends=ends,p=p)
        return
    if mode!="compare":
        raise ValueError(mode)
    base = Path(__file__).resolve().parents[3] / "baseline/.artifacts/src"
    sys.path.insert(0,str(base/"phasecoder"))
    from phasecoder_jax import phasecoder_model,checkpoint_utils
    import importlib.util
    import jax
    from phasecoder_jax import utils
    src = base / "phasecoder-pristine-7db2e47c/phasecoder_jax/phasecoder_model.py"
    spec=importlib.util.spec_from_file_location("phasecoder_jax.original",src)
    orig=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(orig)
    model=checkpoint_utils.load_model()
    with np.load("logs/phase_realcheck.npz") as d:
        mpe=phasecoder_model.arbitrary_mic_geometry_embeddings(d["xyz"]).astype(np.float32)[None]
        @jax.jit
        def apply(x):
            return orig.PhasecoderModel.__call__(model,utils.get_mag_phase_features(x),mpe,train=False)[0]
        p=np.concatenate([apply(x[None]) for x in d["pcm"]])
        print("end,status,torch,jax,max_abs")
        for end,a,b in zip(d['ends'],d['p'],p):
            print(end,'match' if a.argmax()==b.argmax() else 'different',a.argmax(),b.argmax(),np.abs(a-b).max())
        np.savez("results/raw/phase_realcheck.npz",ends=d['ends'],torch=d['p'],jax=p)
if __name__=='__main__':
    main(sys.argv[1])
