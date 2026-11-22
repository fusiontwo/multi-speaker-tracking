"""Launch all original RAISE backends with explicit isolated dependency paths.

The earlier component commands required different PYTHONPATH overlays. Persist
this combined path/installed-version manifest instead of relying on shell state.
Credentials are inherited only in the environment and are never serialized.
"""
import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluation.io import digest


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True)
    parser.add_argument('--stage',choices=['run','preflight'],default='run')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[1]
    if Path.cwd()!=root:raise ValueError('Run from the baseline workspace root')
    paths=[root/p for p in ['.runtime/stable_audio_dependencies','.runtime/sam_audio_dependencies',
        'vendor/stable_audio_tools','vendor/sam_audio','vendor/dacvae','vendor/perception_models']]
    if any(not p.is_dir() for p in paths):raise FileNotFoundError('An original dependency overlay is missing')
    environment=dict(os.environ)
    environment['PYTHONPATH']=os.pathsep.join(map(str,paths))
    probe="""import importlib.metadata,importlib.util,json,sys
names=['torch','numpy','transformers','accelerate','safetensors','torchaudio','torchsde','alias-free-torch','vector-quantize-pytorch']
print(json.dumps(dict(versions={n:importlib.metadata.version(n) for n in names},modules={n:importlib.util.find_spec(n).origin for n in ['stable_audio_tools','sam_audio']},python=sys.version)))"""
    completed=subprocess.run([sys.executable,'-c',probe],env=environment,text=True,capture_output=True,check=True)
    record=json.loads(completed.stdout)
    record.update(PYTHONPATH=environment['PYTHONPATH'],launcher_sha256=digest(__file__),
                  command=[sys.executable,'-m','baselines.raise.benchmark',args.stage,'--output',args.output],
                  credential_policy='inherited environment only, no secret values logged')
    # Different command stage is permitted; effective package/code identity is fixed.
    path=Path(args.output)/'runtime_environment.json'
    comparable={k:v for k,v in record.items() if k!='command'}
    if path.exists():
        old=json.loads(path.read_text())
        if {k:v for k,v in old.items() if k!='command'}!=comparable:
            raise ValueError('Runtime package/path/source identity changed')
    else:path.write_text(json.dumps(record,indent=2))
    os.execvpe(sys.executable,record['command'],environment)


if __name__=='__main__':main()
