from pathlib import Path
import os
import sys
import time
import resource

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                  OPENBLAS_NUM_THREADS='1', PRA_NUM_THREADS='2', MPLCONFIGDIR=str(OUT.parent/'cache/mpl'),
                  HF_HUB_OFFLINE='1', TORIO_USE_FFMPEG_VERSION='5')
from shared import HERE, ROOT, TREE, INPUT, CFG, HOLD, RELEASE, get_pt, filepath, sha, read, dump, tensor_hash
import torch
from src.training import network_TACDeFTAN2 as net
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
START = time.monotonic()
manifest = read(HERE/'preflight.json')
job = HERE/(HERE/'submitted').read_text().split()[1]
cfg = read(CFG)
assert sha(CFG)==manifest['config_sha']
assert not torch.cuda.is_initialized() and len(os.sched_getaffinity(0))<=2

def model(label):
    path, digest = (INPUT/'hold3.pt', HOLD) if label=='hold3' else (TREE/'checkpoints/spatex_variable.pt', RELEASE)
    m = net.Net(**cfg['model_params'])
    m.load_state_dict(get_pt(path,digest)['model_state_dict'],strict=True)
    return m

def scene(split,i):
    r = manifest['sets'][split]['rows'][i]
    return get_pt(filepath(split,i),r['sha256'])

def finish(name, payload):
    assert not torch.cuda.is_initialized()
    payload['resources'] = dict(wall_s=time.monotonic()-START, max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                cpu_affinity=sorted(os.sched_getaffinity(0)),cuda_initialized=False,torch=str(torch.__version__))
    dump(OUT/name,payload)
