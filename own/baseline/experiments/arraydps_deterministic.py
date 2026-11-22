"""Check deterministic-backend availability for the released sampler on one LOCATA recording."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import hashlib
import soundfile as sf
from evaluation.io import digest
from experiments.arraydps_repeatability import ORIGINAL, ROOT, compare


def worker(output):
    import torch
    from baselines.arraydps.run import main as run
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise ValueError('Set the cuBLAS workspace before CUDA initialization')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    cmd=json.loads((ORIGINAL/'command.json').read_text())['command']
    args=cmd[cmd.index('--manifest'):]
    args[args.index('--output')+1]=str(output)
    sys.argv=['baselines.arraydps.run',*args]
    run()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worker',type=Path)
    a=p.parse_args()
    if a.worker:
        worker(a.worker)
        return
    root=ROOT/'deterministic_backend';root.mkdir(exist_ok=True)
    runs=[]
    for i in (1,2):
        folder=root/f'trial_{i}';folder.mkdir(exist_ok=True)
        log=folder/'command.log'
        if not (folder/'run.json').exists():
            cmd=['.venv-gpu/bin/python','-u','-m','experiments.arraydps_deterministic','--worker',str(folder)]
            with log.open('w') as f:
                proc=subprocess.run(cmd,env=dict(os.environ,CUBLAS_WORKSPACE_CONFIG=':4096:8'),stdout=f,stderr=subprocess.STDOUT)
            if proc.returncode:
                err=log.read_text().splitlines()[-1]
                if 'deterministic' not in err.lower():raise RuntimeError(err)
                r=dict(status='native_kernel_rejects_deterministic_execution',error=err,exit_code=proc.returncode,
                       command=cmd,log_sha256=digest(log),code_sha256=digest(__file__))
                (root/'summary.json').write_text(json.dumps(r,indent=2)+'\n')
                print(err);return
        runs.append(folder)
    stats=compare(*runs,'reference')+compare(*runs,'virtual')
    hashes=[{p.name:digest(p) for p in sorted(folder.glob('trial*.wav'))} for folder in runs]
    samples=[{p.name:hashlib.sha256(sf.read(p,dtype='float32')[0].astype('<f4',copy=False).tobytes()).hexdigest()
              for p in sorted(folder.glob('trial*.wav'))} for folder in runs]
    result=dict(sample_bitwise_equal=samples[0]==samples[1],decoded_float32_sha256=samples,status='two_deterministic_backend_runs_completed',bitwise_equal=hashes[0]==hashes[1],
                waveform_hashes=hashes,matched=stats,code_sha256=digest(__file__),
                receipts={str(f/'run.json'):digest(f/'run.json') for f in runs},
                scope='Separate deterministic-backend diagnostic. Both runs use the same upstream sampler, inputs, weights and seed as the released-code recipe.')
    cli=root/'cli_trial'
    if (cli/'run.json').is_file():
        if not json.loads((cli/'run.json').read_text())['deterministic_backend']:raise ValueError('CLI did not enable deterministic backend')
        sample={p.name:hashlib.sha256(sf.read(p,dtype='float32')[0].astype('<f4',copy=False).tobytes()).hexdigest() for p in sorted(cli.glob('trial*.wav'))}
        result.update(public_cli_decoded_float32_sha256=sample,public_cli_sample_parity=sample==samples[0],public_cli_receipt_sha256=digest(cli/'run.json'))
    (root/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['status'],'identical decoded samples:',result['sample_bitwise_equal'],'CLI:',result.get('public_cli_sample_parity'))


if __name__=='__main__':main()
