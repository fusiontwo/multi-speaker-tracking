"""Run every LOCATA moving-source recording and compare the two prespecified speech-frame diagnostics."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from scipy.io import wavfile
from phasecoder_frames import azimuth_probabilities, LOCATA_NAO_EIGHT
from phasecoder_locata_geometry import tracked_geometry
from phasecoder_jax import checkpoint_utils, phasecoder_model


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
parser.add_argument('--pilot',action='store_true')
parser.add_argument('--independent',action='store_true')
parser.add_argument('--tracked-microphones',action='store_true')
args=parser.parse_args()
base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
out=args.output.resolve()
out.mkdir(parents=True,exist_ok=True)
source_hash=digest(Path(phasecoder_model.__file__))
score_script=base/'recipes/phasecoder_locata_diagnostic.py'
score_python=root/'env'/('community-independent' if args.independent else 'community')/'bin/python'
identity=dict(python=sys.executable,model_source_sha256=source_hash,scorer_sha256=digest(score_script),
              frontend_sha256=digest(base/'recipes/phasecoder_frames.py'),channels=list(range(8)),window_s=.25)
if args.independent:
    assert Path(sys.executable).parent.resolve()==(root/'env/phasecoder-independent/bin').resolve()
    identity.update(independent=True,scorer_python=str(score_python))
if args.tracked_microphones:
    identity.update(tracked_microphones=True,geometry_source_sha256=digest(base/'recipes/phasecoder_locata_geometry.py'))
if (out/'configuration.json').is_file():
    assert read(out/'configuration.json')==identity
else:
    (out/'configuration.json').write_text(json.dumps(identity,indent=2)+'\n')
pose=read(root/'data/phase-locata-task3/manifest.json')
roster=sorted({(Path(r['file']).parts[0],Path(r['file']).parts[2]) for r in pose})
control=('eval','recording4')
assert len(roster)==8 and control in roster
order=[control] if args.pilot else [control,*[item for item in roster if item!=control]]
model=None
geometry=phasecoder_model.arbitrary_mic_geometry_embeddings(LOCATA_NAO_EIGHT)
reports=[]
for split,recording in order:
    folder=out/(split+'-'+recording)
    folder.mkdir(exist_ok=True)
    receipt=folder/'recordings.json'
    diagnostic=folder/('single-active-centroid-clock-diagnostic.json' if args.tracked_microphones else 'single-active-diagnostic.json')
    probabilities=folder/'probabilities.npz'
    if not diagnostic.is_file():
        with tempfile.TemporaryDirectory(dir=os.environ.get('XDG_RUNTIME_DIR'),prefix='locata-task3-') as work:
            scratch=Path(work)
            subprocess.run([root/'env/data/bin/python',base/'tools/prepare_phase_trajectory.py',
                            '--recording',split+'/'+recording,'--destination',scratch,'--required-time',
                            *(['--locked-members'] if args.independent or args.tracked_microphones else [])],check=True)
            assets=read(scratch/(split+'-'+recording+'.json'))
            row,=(r for r in assets if r['file'].endswith('/audio_array_benchmark2.wav'))
            source=scratch/row['file']
            assert digest(source)==row['sha256'] and len(assets)==6
            rate,pcm=wavfile.read(source,mmap=True)
            assert rate==48000 and pcm.ndim==2 and pcm.shape[1]==12 and pcm.dtype.kind=='f'
            frame_count=(len(pcm)+2)//3//4000
            if receipt.is_file():
                saved,=read(receipt)
                assert saved['assets']==assets and digest(probabilities)==saved['sha256']
            else:
                raw_run=root/'outputs/phase-published-trajectory'
                reuse=not (args.independent or args.tracked_microphones) and (split,recording)==control and (raw_run/'recordings.json').is_file()
                if reuse:
                    previous=read(raw_run/'recordings.json')
                    assert previous['audio']==row and previous['model_source_sha256']==source_hash
                    assert previous['single_250ms_window_step_s']==.25 and previous['frames']==frame_count
                    assert previous['posterior_sha256']==digest(raw_run/'probabilities.npz')
                    shutil.copyfile(raw_run/'probabilities.npz',probabilities)
                else:
                    if model is None:
                        model=checkpoint_utils.load_model()
                    if args.tracked_microphones:
                        pose_row,=(r for r in assets if r['file'].endswith('/position_array_benchmark2.txt'))
                        geometry,geometry_receipt=tracked_geometry(scratch/pose_row['file'],pose_row['sha256'])
                    values=azimuth_probabilities(model,geometry,pcm[:,:8],rate,fractional_pcm=True)
                    np.savez_compressed(probabilities,azimuth=values)
                saved=dict(source=row['file'],input_sha256=row['sha256'],assets=assets,frames=frame_count,
                           output=probabilities.name,sha256=digest(probabilities),
                           previous_raw_run='phase-published-trajectory' if reuse else None)
                if args.tracked_microphones:
                    saved['tracked_geometry']=geometry_receipt
                receipt.write_text(json.dumps([saved],indent=2)+'\n')
            subprocess.run([score_python,score_script,folder,'--data',scratch,
                            '--task3-recording','--appendix-grid',
                            *(['--microphone-centroid','--recorded-clock'] if args.tracked_microphones else [])],check=True)
    row,=read(receipt)
    assert row['source'].startswith(f'{split}/task3/{recording}/') and digest(probabilities)==row['sha256']
    with np.load(probabilities) as arrays:
        p=arrays['azimuth']
        assert p.shape==(row['frames'],38) and np.isfinite(p).all() and np.allclose(p.sum(axis=1),1,atol=1e-5)
    result,=read(diagnostic)['per_recording']
    assert result['source']==row['source']
    reports.append(dict(result,frames=row['frames'],posterior_sha256=row['sha256'],input_sha256=row['input_sha256']))
    print(split,recording,row['frames'],result['evaluated_centers'],flush=True)


def summarize(rows):
    active=sum(r['evaluated_centers'] for r in rows)
    found=sum(r['detected'] for r in rows)
    return dict(recordings=len(rows),frames=sum(r['frames'] for r in rows),speech_centers=active,detected=found,
                external_vad_MAE_deg=sum(r['external_vad_error_sum'] for r in rows)/active if active else None,
                detected_MAE_deg=sum(r['sum_angular_error'] for r in rows)/found if found else None)


result=dict(pilot=args.pilot,published_MAE_deg=9.85,protocol='Speech activity and averaging in the paper are unverified.',
            pooled=summarize(reports),per_recording=reports)
if not args.pilot:
    splits={s:summarize([r for r in reports if r['source'].startswith(s+'/')]) for s in ('dev','eval')}
    assert splits['dev']['recordings']==3 and splits['eval']['recordings']==5
    result.update(splits=splits,equal_split_average={
        k:sum(v[k] for v in splits.values())/2 if all(v[k] is not None for v in splits.values()) else None
        for k in ('external_vad_MAE_deg','detected_MAE_deg')})
filename='pilot-diagnostic.json' if args.pilot else 'all-frames-diagnostic.json'
(out/filename).write_text(json.dumps(result,indent=2)+'\n')
print(result['pooled'],flush=True)
