"""Five complete per-recording adaptation epochs, with the independently trained local teacher."""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import numpy as np
from baselines.mca_dcf_ds.session_nsd import identity_overlap_mean,binary_segments
from evaluation.io import digest,read_jsonl
from evaluation.metrics import diarization
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score
from experiments.notsofar_challenge_diarizers import official_reference
from experiments.mca_reconstructed_teacher import OUT as TEACHER,PARENT
from scripts.serial_experiments import save

ROOT=Path('results/metrics/mca_five_epoch_local_teacher')
M=Path('results/metrics')

def process(split,idx,session_info):
    label=f'{idx:03d}'
    corpus=M/'mca_session_enrolled_features'/split/label
    src=M/'nsd_full_cohort'/split/label/'nsd'
    dst=ROOT/split/label;dst.mkdir(parents=True,exist_ok=True)
    # Preserve the first optimizer in each split on disk. The remaining independent full-session
    # optimizers use a rolling RAM-backed workspace. Model hashes and full outputs remain durable.
    train=dst/'adapted' if idx==0 else Path('/dev/shm/multispeaker_mca_kd')/split/label
    teacher=TEACHER/'selected.pt';provenance=TEACHER/'teacher_manifest.json'
    done=dst/'complete.json'
    if done.exists():
        r=json.loads(done.read_text())
        if r['teacher_sha256']!=digest(teacher) or any(digest(dst/n)!=v for n,v in r['files'].items()):
            raise ValueError('Invalid recorded adaptation')
        return r
    prior=json.loads((src/'summary.json').read_text())['prediction']
    sid=prior['session'];s=session_info[sid]
    if s['split']!=split or json.loads((corpus/'summary.json').read_text())['source_recording']!=sid:raise ValueError('Adaptation session mismatch')
    args=['.venv-gpu/bin/python','-u','-m','baselines.mca_dcf_ds.train_adaptation','--corpus',str(corpus),'--student',str(PARENT),
          '--teacher',str(teacher),'--teacher-manifest',str(provenance),'--batch-size','4','--output',str(train),'--resume']
    if not (train/'completion.json').is_file():
        with (dst/'adaptation.log').open('a') as log:subprocess.run(args,check=True,stdout=log,stderr=subprocess.STDOUT)
    final=json.loads((train/'completion.json').read_text());weight=train/'latest.pt'
    teacher_hash=digest(teacher)
    if final['epochs']!=5 or final['checkpoint_sha256']!=digest(weight):raise ValueError('Incomplete five-epoch training')
    ref=json.loads((src/'probabilities.npz.json').read_text())
    if ref['input_sha256']!=digest(src/'windows.npz') or ref['input_metadata_sha256']!=digest(src/'windows.json'):
        raise ValueError('Different pre-adaptation input')
    prob=dst/'probabilities.npz'
    cmd=['.venv-gpu/bin/python','-u','-m','baselines.mca_dcf_ds.run','nsd','--inputs',str(src/'windows.npz'),
         '--metadata',str(src/'windows.json'),'--output',str(prob),'--checkpoint',str(weight),'--seed','2026']
    with (dst/'inference.log').open('w') as log:subprocess.run(cmd,check=True,stdout=log,stderr=subprocess.STDOUT)
    meta=json.loads((src/'windows.json').read_text())
    with np.load(src/'stitched.npz') as old:bound=old['boundaries_seconds'];old_coverage=old['speaker_coverage']
    with np.load(prob) as native:
        y,cov,_=identity_overlap_mean(native['activity'],meta['window_starts_frames'],np.array(meta['global_slot_indices']),len(bound)-1,len(meta['speakers']))
    if not np.array_equal(old_coverage,cov):raise ValueError('Adaptation changed identity/temporal coverage')
    # The frozen predecessor threshold is >0.5 (same frame boundaries and global discovery IDs).
    pred=binary_segments(y>.5,meta['speakers'],bound)
    save(dst/'prediction.json',dict(session=sid,recording=prior['recording'],segments=pred,weight_sha256=final['checkpoint_sha256']))
    outputs={}
    with tempfile.TemporaryDirectory() as tmp,gzip.open(dst/'per_turn.jsonl.gz','wt',compresslevel=4) as f:
        work=Path(tmp);reference,uem=official_reference(s,work)
        for name,segments in [('before',prior['segments']),('after',pred)]:
            z=diarization(s['utterances'],segments,s['uem'],0.,False)
            check=nist_score('input',dict(segments=segments),reference,uem,work)
            if max(abs(z[k]-v) for k,v in check.items())>.005001:raise ValueError('NIST cross-check mismatch')
            outputs[name]=z
            for row in attach_prediction(s,prior['recording'],name,segments,z):
                f.write(json.dumps(row,allow_nan=False)+'\n')
    for k in ['protocol.json','epochs.json','completion.json']:
        shutil.copyfile(train/k,dst/('training_'+k))
    save(dst/'commands.json',dict(training=args,inference=cmd))
    artifacts=['commands.json','training_epochs.json','training_protocol.json','training_completion.json','probabilities.npz','probabilities.npz.json','prediction.json','per_turn.jsonl.gz']
    entry=dict(session=sid,teacher_sha256=teacher_hash,student_parent_sha256=digest(PARENT),adapted_model_sha256=final['checkpoint_sha256'],
        checkpoint_storage=str(weight) if idx==0 else 'Temporary per-recording optimizer; committed SHA256 and retained native posterior/epochs.',
        epochs=5,total_training_windows=final['examples'],metrics=outputs,baseline_input_sha256=ref['input_sha256'],files={f:digest(dst/f) for f in artifacts})
    save(done,entry)
    if idx and weight.is_file() and digest(weight)==entry['adapted_model_sha256']:
        # Only this run's temporary derived optimizer, after publishing verified outputs.
        weight.unlink()
    return entry


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--split',choices=['dev','test'],required=True);ap.add_argument('--first',action='store_true');a=ap.parse_args()
    base=ROOT/a.split;base.mkdir(parents=True,exist_ok=True)
    data={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss' and s['split']==a.split}
    n={'dev':6,'test':54}[a.split]
    if len(data)!=n:raise ValueError('Incomplete LibriCSS roster')
    if a.split=='test' and not (ROOT/'dev/first.json').is_file():raise ValueError('Development integration must finish before test')
    receipts={}
    for idx in range(1 if a.first else n):
        v=process(a.split,idx,data)
        receipts[v['session']]=digest(base/f'{idx:03d}'/'complete.json')
        print(a.split,idx+1,v['session'],v['metrics']['before']['DER'],v['metrics']['after']['DER'],flush=True)
    save(base/('first.json' if a.first else 'summary.json'),dict(recordings=len(receipts),receipts=receipts,teacher_manifest_sha256=digest(TEACHER/'teacher_manifest.json'),
        code_sha256=digest(__file__),scope='Per-recording unsupervised adaptation of the qualified LibriCSS NSD frontend at fixed 5 epochs and alpha=.005. Separately optimized NOTSOFAR train-only teacher, unpublished original teacher missing. References used for scoring after posterior persistence.'))

if __name__=='__main__':main()
