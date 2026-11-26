"""Run the released microphone layout with the verified checkpoint loader and PE length fix."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
parser=argparse.ArgumentParser()
parser.add_argument('corpus',choices=['locata','rsl','rsl_dev','rsl_dev_local','gi_control','direction_control','task3_figure','task3_markers','figure_window','task3'])
parser.add_argument('output',type=Path)
parser.add_argument('--pilot',action='store_true')
parser.add_argument('--odas-frame',action='store_true')
parser.add_argument('--fractional-pcm',action='store_true')
parser.add_argument('--tracked-microphones',action='store_true',help='Read LOCATA static microphone coordinates from the release pose files.')
parser.add_argument('--plot-clock',action='store_true')
parser.add_argument('--paper-mic-order',action='store_true',help='Figure 4 diagnostic using the paper\'s microphone identity for each patch')
parser.add_argument('--restore-test-inputs',action='store_true',help='Recover the tested RSL inputs while streaming the development archive.')
parser.add_argument('--raw-directory',type=Path,help='Use publisher-matched RSL development WAVs from this directory.')
parser.add_argument('--reuse-pilot',type=Path)
parser.add_argument('--independent',action='store_true',help='Run every Task 3 waveform in the separate environment.')
args=parser.parse_args()
repo=root/'src/phasecoder'
model=repo/'phasecoder_jax/phasecoder_model.py'
release=subprocess.check_output(['git','-C',str(repo),'show','HEAD:phasecoder_jax/phasecoder_model.py'],text=True)
a=release.index('    mic_positional_embedding = jnp.repeat(')
b=release.index('\n\n',a)
modified=model.read_text()
i=modified.index('    # Patches flatten (frame, microphone)')
j=modified.index('\n\n',i)
source=modified[:i]+release[a:b]+modified[j:]
if args.paper_mic_order:
    if args.corpus!='task3_markers':parser.error('--paper-mic-order requires task3_markers')
    source=modified
with tempfile.TemporaryDirectory() as folder:
    temp=Path(folder)
    shutil.copytree(repo/'phasecoder_jax',temp/'phasecoder_jax',ignore=shutil.ignore_patterns('__pycache__'))
    (temp/'phasecoder_jax/phasecoder_model.py').write_text(source)
    (temp/'checkpoints').symlink_to(repo/'checkpoints',target_is_directory=True)
    extra=(['--pilot'] if args.pilot else [])+(['--odas-frame'] if args.odas_frame else [])
    if args.fractional_pcm:
        extra.append('--fractional-pcm')
    if args.tracked_microphones:
        if args.corpus not in ('locata','task3','task3_markers'):
            parser.error('--tracked-microphones requires LOCATA tasks 1–3')
        extra.append('--tracked-microphones')
    if args.plot_clock:
        assert args.corpus == 'task3_figure'
        extra.append('--plot-clock')
    if args.paper_mic_order:extra.append('--paper-mic-order')
    if args.restore_test_inputs:
        if args.corpus!='rsl_dev' or args.pilot:
            parser.error('--restore-test-inputs requires the complete rsl_dev archive')
        extra.append('--restore-test-inputs')
    if args.raw_directory:
        if args.corpus not in ('task3_markers','figure_window') and (args.corpus!='rsl_dev_local' or not args.fractional_pcm):
            parser.error('--raw-directory requires a Figure 4 recording or rsl_dev_local --fractional-pcm')
        extra.extend(['--raw-directory',str(args.raw_directory.resolve())])
    if args.reuse_pilot:
        extra+=['--reuse-pilot',str(args.reuse_pilot)]
    if args.independent:
        if args.corpus not in ('task3','task3_markers') or args.reuse_pilot:
            parser.error('--independent requires Task 3 and fresh waveform inference')
        extra.append('--independent')
    if args.corpus in ('rsl_dev','rsl_dev_local','task3_markers'):
        args.output.mkdir(exist_ok=True,parents=True)
        run=args.output/'command.json'
        identity=dict(python=sys.executable,corpus=args.corpus,pilot=args.pilot,fractional_pcm=args.fractional_pcm,
                      source_commit=subprocess.check_output(['git','-C',repo,'rev-parse','HEAD'],text=True).strip(),
                      packages={name:importlib.metadata.version(name) for name in ('jax','jaxlib','flax','tensorstore')},
                      model_sha256=hashlib.sha256(source.encode()).hexdigest(),
                      checkpoint_files={str(p.relative_to(repo)):hashlib.sha256(p.read_bytes()).hexdigest()
                                        for p in sorted((repo/'checkpoints/v1').rglob('*')) if p.is_file()})
        if args.tracked_microphones:
            identity['tracked_microphones']=True
        if run.exists():
            assert json.loads(run.read_bytes())==identity
        else:
            run.write_text(json.dumps(identity,indent=2)+'\n')
    subprocess.run([sys.executable,str(base/'recipes'/f'phasecoder_{args.corpus}.py'),str(args.output),*extra],
                   env=dict(os.environ,PYTHONPATH=str(temp)),check=True)
(args.output/'layout.json').write_text(json.dumps(dict(layout='paper frame-major jnp.tile' if args.paper_mic_order else 'release jnp.repeat',model_sha256=hashlib.sha256(source.encode()).hexdigest(),
                                    loader_sha256=hashlib.sha256((repo/'phasecoder_jax/checkpoint_utils.py').read_bytes()).hexdigest()),indent=2)+'\n')
