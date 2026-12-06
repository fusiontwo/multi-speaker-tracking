"""Run the public 6M geometry positive control in a fresh CUDA process."""
import sys
import time
from pathlib import Path
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root))
import phase
from geometry import measure
out=phase.OUT/'6m-control.json'
if not out.exists():
    import numpy as np
    from flax import nnx
    started=time.time()
    scope,_=phase.native.setup()
    pool=phase.R.load_pool(phase.R.train_pool_files(9,900))
    cu,mh,_,ut=phase.R.import_official()
    hp=mh.HParams()
    model=cu.load_model(checkpoint_path=phase.R.tb.CKPT,hparams=hp)
    gd,params,rest=nnx.split(model,nnx.Param,...)
    m=phase.G._gate3d_microphones(np.random.default_rng(771),phase.B,4)
    measure(phase.base,{**scope,'gd':gd,'rest':rest,'hp':hp,'ut':ut},params,m,pool[:600],out)
    phase.timed('6m_positive_control_process',started)
