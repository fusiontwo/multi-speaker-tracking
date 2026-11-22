"""Trace supported arithmetic across one actual 400-step original ArrayDPS inference."""
import json
from pathlib import Path
import sys
import numpy as np
import soundfile as sf
import torch
from torch.utils.flop_counter import FlopCounterMode,flop_registry

from baselines.arraydps.run import main as original_run
from experiments.native_compute_profile import Operators
from evaluation.io import digest


def main():
    scope=Path('results/metrics/locata_arraydps/dev_recording1')
    native=json.loads((scope/'run.json').read_text())
    if native['steps']!=400 or native['num_sources']!=2:raise ValueError('Original full sampling required')
    root=Path('results/metrics/native_compute');run=root/'arraydps_full_sampler'
    cmd=json.loads((scope/'command.json').read_text())['command']
    args=cmd[cmd.index('--manifest'):]
    args[args.index('--output')+1]=str(run)
    sys.argv=['baselines.arraydps.run',*args]
    observed=Operators()
    with observed,FlopCounterMode(display=False) as counter:original_run()
    result=json.loads((run/'run.json').read_text())
    delta=[]
    for name in sorted(p.name for p in scope.glob('trial*.wav')):
        x,sr=sf.read(scope/name);y,sr2=sf.read(run/name)
        if sr!=sr2 or x.shape!=y.shape:raise ValueError('Instrumented output shape changed')
        delta.append(dict(name=name,max_abs=float(np.max(abs(y-x))),relative_rms=float(np.linalg.norm(y-x)/np.linalg.norm(x))))
    ops={str(k):int(v) for k,v in counter.get_flop_counts()['Global'].items()}
    registered={str(op) for op in flop_registry}
    m=native['measurements'][0]
    report=dict(component='ArrayDPS',device='cuda',registered_FLOPs=counter.get_total_flops(),per_op_FLOPs=ops,steps=result['steps'],
        uninstrumented_wall_seconds=m['sampling_and_postfilter_seconds'],uninstrumented_RTF=m['RTF'],uninstrumented_peak_GPU_bytes=m['peak_gpu_memory_bytes'],
        observed_operator_calls=dict(observed.calls),ops_outside_registry={k:v for k,v in observed.calls.items() if k not in registered},
        uninstrumented_receipt_sha256=digest(scope/'run.json'),instrumented_receipt_sha256=digest(run/'run.json'),
        waveform_parity=delta,scope='One full 400-step original-prior run including gradients, FCP, Pytorch setup and resampling wrapper. PyTorch registered shape formulas omit unregistered operators and NumPy/other native operations. Report uninstrumented timing separately. This is a single LOCATA source-count-oracle condition.',
        runner_sha256=digest(__file__))
    (root/'arraydps_cuda.json').write_text(json.dumps(report,indent=2)+'\n')
    print('registered operations',report['registered_FLOPs'],'relative RMS differences',[r['relative_rms'] for r in delta],flush=True)


if __name__=='__main__':main()
