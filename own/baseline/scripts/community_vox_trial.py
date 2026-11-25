"""Freeze a full Community-1/VoxConverse trial and score its blind predictions against the original release."""
import argparse
from importlib.metadata import version
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import zipfile

import soundfile as sf

from common.file_hash import sha256_file
from evaluation.io import read_rttm_recording

B=Path('results/audit_16/confirm_20261125')
SOURCE=Path('results/audit_16/web/beyond_voxconverse.json')
ROOT=Path('data_external/beyond_voxconverse')


def read(path):
    return json.loads(path.read_text())


def freeze(path, value):
    with tempfile.NamedTemporaryFile(mode='w',dir=path.parent) as f:
        json.dump(value,f,indent=2)
        f.write('\n')
        f.flush()
        try:
            os.link(f.name,path)
        except FileExistsError:
            if read(path)!=value:
                raise ValueError(f'Input or environment changed for {path}')


def trial(weights,device):
    source=read(SOURCE)
    ref=source['sources']['test']
    files=ref['files']
    ids={p.stem for p in (ROOT/'test').glob('*.wav')}
    if len(ids)!=232 or set(files)!=ids or ref['exclusions'] or source['annotation_commit']!='24bf60be297701cd7e4ef18550c6d390c1b87365':
        raise ValueError('Different original VoxConverse test split')
    verified=read(B/'community_sdm_condition/verified.json')
    published=[line for line in (weights/'README.md').read_text().splitlines() if '[VoxConverse]' in line]
    if len(published)!=1 or '(v0.3)' not in published[0] or published[0].split('|')[3].strip()!='11.2':
        raise ValueError('Different released model card condition')
    registered=read(Path('docs/reproduction/runtime_config_provenance.json'))['pyannote_community1']
    names=['README.md','config.yaml','embedding/pytorch_model.bin','segmentation/pytorch_model.bin','plda/plda.npz','plda/xvec_transform.npz']
    hashes={n:sha256_file(weights/n) for n in names}
    if hashes!=verified['author_file_sha256'] or registered['revision']!=verified['revision']:
        raise ValueError('Checkpoint differs from the verified author release')
    order=sorted(ids,reverse=device=='cpu')
    return dict(sessions=order,audio_source_sha256=sha256_file(SOURCE),wav_archive_md5=ref['published_md5'],
                reference_revision=source['annotation_commit'],archive_sha256=source['annotations_sha256'],
                model_revision=registered['revision'],model_sha256=hashes,target_DER_percent='11.2',device=device,
                python=sys.version,environment=str(Path(sys.prefix).resolve()),
                versions={name:version(name) for name in ['torch','soundfile','pyannote.audio','pyannote.metrics','pyannote.core']},
                inference_input='released mono waveform only',oracle_count=False,collar=0.,skip_overlap=False,
                uem='whole waveform on its native sample clock',
                python_hash_seed=23 if device=='cpu' else 2026,
                runner_sha256={p:sha256_file(p) for p in ['common/diarization_runner.py','baselines/pyannote_community1/run.py']})


def score(out,identity):
    from pyannote.core import Segment,Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate
    from scripts.score_community_corpora import annotation
    recordings=read(SOURCE)['sources']['test']['files']
    hypotheses=out/'meetings'
    if {p.stem for p in hypotheses.glob('*.json')}!=set(recordings):
        raise ValueError('Incomplete acoustic inference')
    archive=ROOT/'annotations.zip'
    if sha256_file(archive)!=identity['archive_sha256']:
        raise ValueError('Reference release has changed')
    results={}
    metric=DiarizationErrorRate(collar=0.,skip_overlap=False)
    with zipfile.ZipFile(archive) as refs,tempfile.TemporaryDirectory() as temp:
        for sid in identity['sessions']:
            wave=ROOT/'test'/(sid+'.wav')
            rec=recordings[sid]
            src=sha256_file(wave)
            pred=hypotheses/(sid+'.json')
            row=read(pred)
            info=sf.info(wave)
            if (src!=rec['audio_sha256'] or row['audio_sha256']!=src or row['audio']!=wave.name or
                    row['input_seconds']!=info.duration or (info.samplerate,info.channels)!=(16000,1) or
                    (row['peak_cuda_allocated_bytes'] is not None)!=(identity['device']=='cuda')):
                raise ValueError(f'Audio or inference device differs: {sid}')
            data=refs.read(f"voxconverse-{identity['reference_revision']}/test/{sid}.rttm")
            if hashlib.sha256(data).hexdigest()!=rec['rttm_sha256']:
                raise ValueError(f'Different original annotations: {sid}')
            rttm=Path(temp)/(sid+'.rttm')
            rttm.write_bytes(data)
            turns=read_rttm_recording(rttm,sid)
            uem=Timeline([Segment(0.,info.duration)],uri=sid)
            components=metric(annotation(sid,turns),annotation(sid,row['segments']),uem=uem,detailed=True)
            results[sid]=dict(prediction_sha256=sha256_file(pred),audio_sha256=src,reference_sha256=rec['rttm_sha256'],
                              components=components,estimated_speakers=len({s['speaker'] for s in row['segments']}))
    return dict(recordings=len(results),trial_sha256=sha256_file(out/'trial.json'),scoring_source_sha256=sha256_file(__file__),
                DER_percent=100*abs(metric),sessions=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','score'])
    p.add_argument('out',type=Path)
    p.add_argument('weights',type=Path)
    p.add_argument('device',choices=['cpu','cuda'])
    a=p.parse_args()
    identity=trial(a.weights,a.device)
    if a.action=='prepare':
        freeze(a.out/'trial.json',identity)
    else:
        if read(a.out/'trial.json')!=identity:
            raise ValueError('Scoring inputs differ from inference registration')
        result=score(a.out,identity)
        freeze(a.out/'score.json',result)
        print(result['recordings'],result['DER_percent'])
