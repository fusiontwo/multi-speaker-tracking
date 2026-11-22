"""Session-isolated KD training on a complete, hashed native-feature corpus.

Requires an independently trained teacher with supplied provenance. This driver
does not substitute a copy of the SC student for the missing MCA teacher. Its
current feature contract is the explicitly qualified LibriCSS profile; even a
successful run is not automatically original NOTSOFAR/MCA reproduction.
"""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from evaluation.io import digest,read_jsonl
from .adaptation_corpus import iter_training_windows
from .kd_adaptation import KDAdaptation
from .session_nsd import BANK
from .upstream import load_predecessor_nsd


def checkpoint_contract(student, teacher, teacher_manifest, corpus_summary):
    manifest=json.loads(Path(teacher_manifest).read_text())
    required={'checkpoint_sha256','training_role','training_data_source',
              'training_recording_ids','source_references','checkpoint_format'}
    if required-set(manifest):raise ValueError('Teacher training provenance is incomplete')
    if manifest['checkpoint_sha256']!=digest(teacher):raise ValueError('Teacher checkpoint hash mismatch')
    if digest(student)==digest(teacher):raise ValueError('SC student copy is not a verified separately trained teacher')
    if manifest['training_role']!='single_speaker_training_set_simulation_teacher':
        raise ValueError('Teacher must declare the MCA training-set simulation role')
    if manifest['checkpoint_format']!='author_nsd_model_and_configs':
        raise ValueError('Strict author NSD checkpoint format required')
    if not manifest['training_data_source'] or not manifest['source_references'] or not manifest['training_recording_ids']:
        raise ValueError('Auditable teacher training data and source references required')
    if corpus_summary['source_recording'] in manifest['training_recording_ids']:
        raise ValueError('Teacher training overlaps the adaptation recording')
    # This validates a supplied manifest, not an independent certification that
    # an untrusted checkpoint actually underwent the claimed training procedure.
    return manifest


def grouped_batches(corpus,bank,epoch,seed,batch_size,device):
    """Bounded-memory deterministic shuffle; explicit local training choice."""
    rng=random.Random(seed+epoch);buffer=[];ids=[];batch=[]
    def emit(pair):
        key,values=pair
        return key,{k:torch.from_numpy(v).to(device=device,dtype=torch.float32) for k,v in values.items()}
    for pair in iter_training_windows(corpus,bank,seed=seed+epoch):
        buffer.append(pair)
        if len(buffer)<256:continue
        key,values=emit(buffer.pop(rng.randrange(len(buffer))))
        ids.append(key);batch.append(values)
        if len(batch)==batch_size:
            yield ids,{k:torch.stack([r[k] for r in batch]) for k in batch[0]}
            ids=[];batch=[]
    rng.shuffle(buffer)
    for pair in buffer:
        key,values=emit(pair);ids.append(key);batch.append(values)
        if len(batch)==batch_size:
            yield ids,{k:torch.stack([r[k] for r in batch]) for k in batch[0]}
            ids=[];batch=[]
    if batch:yield ids,{k:torch.stack([r[k] for r in batch]) for k in batch[0]}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--corpus',required=True,help='Exactly one prepared source-recording directory')
    p.add_argument('--student',required=True);p.add_argument('--teacher',required=True)
    p.add_argument('--teacher-manifest',required=True);p.add_argument('--output',required=True)
    p.add_argument('--batch-size',type=int,required=True,help='Explicit choice; paper does not provide adaptation batch size')
    p.add_argument('--bank',default=BANK);p.add_argument('--seed',type=int,default=2026)
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    corpus=Path(a.corpus);summary=json.loads((corpus/'summary.json').read_text())
    if summary['status']!='complete_native_feature_corpus' or a.batch_size<1:
        raise ValueError('Complete per-recording corpus and positive batch size required')
    teacher_meta=checkpoint_contract(a.student,a.teacher,a.teacher_manifest,summary)
    expected=set()
    from .adaptation_corpus import training_starts
    for row in read_jsonl(corpus/'mixtures.jsonl'):
        for start in training_starts(row['frames']):
            key=f"{row['mixture_id']}:{start}"
            if key in expected:raise ValueError('Duplicate training window in corpus')
            expected.add(key)
    if len(expected)!=summary['training_windows']:raise ValueError('Corpus/window cardinality mismatch')
    import kaldiio
    with kaldiio.ReadHelper(f'ark:{a.bank}') as reader:bank_items=list(reader)
    bank=np.stack([v for _,v in bank_items]).reshape(len(bank_items),100)
    torch.set_num_threads(4);torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    student,student_info=load_predecessor_nsd(a.student)
    teacher,teacher_info=load_predecessor_nsd(a.teacher)
    if all(torch.equal(v,teacher.state_dict()[k]) for k,v in student.state_dict().items()):
        raise ValueError('Identical neural states cannot establish independent teacher training')
    trainer=KDAdaptation(student,teacher,learning_rate=1e-5,alpha=.005)
    scope='Qualified complete-corpus LibriCSS per-recording adaptation, not original MCA reproduction'
    if summary.get('dataset')=='notsofar':
        scope='Recording-specific NOTSOFAR raw microphone NSD adaptation from estimated Eq.13 labels, local teacher and eligible native eight-second windows'
    protocol=dict(scope=scope,
        original_MCA_reproduction=False,epochs=5,learning_rate=1e-5,alpha=.005,seed=a.seed,
        batch_size=a.batch_size,shuffle='256-example bounded shuffle, explicit local choice',
        source_recording=summary['source_recording'],source_split=summary['source_split'],
        corpus_summary_sha256=digest(corpus/'summary.json'),corpus_manifest_sha256=digest(corpus/'mixtures.jsonl'),
        teacher_checkpoint_sha256=digest(a.teacher),student_checkpoint_sha256=digest(a.student),
        teacher_manifest_sha256=digest(a.teacher_manifest),teacher_manifest=teacher_meta,
        teacher_provenance_independently_certified=False,
        real_padding_bank_sha256=digest(a.bank),expected_windows_per_epoch=len(expected),
        frontend_protocol_sha256=digest(corpus/'protocol.json'),script_sha256=digest(__file__),
        kd_source_sha256=digest('baselines/mca_dcf_ds/kd_adaptation.py'))
    out=Path(a.output);first=0;history=[]
    if out.exists():
        if not a.resume or json.loads((out/'protocol.json').read_text())!=protocol:
            raise ValueError('Resume requires identical corpus, teachers and configuration')
        if (out/'latest.pt').is_file():
            # Earlier local files used NumPy arrays for RNG state.
            saved=torch.load(out/'latest.pt',map_location='cpu',weights_only=False)
            if saved['protocol']!=protocol:raise ValueError('Checkpoint protocol mismatch')
            student.load_state_dict(saved['model'],strict=True);trainer.optimizer.load_state_dict(saved['optimizer'])
            torch.set_rng_state(saved['torch_rng']);torch.cuda.set_rng_state_all(saved['cuda_rng'])
            np.random.set_state(saved['numpy_rng']);random.setstate(saved['python_rng'])
            first=saved['epoch'];history=saved['history']
        elif (out/'epochs.json').exists():
            raise ValueError('Previously completed epochs have no saved optimizer')
    else:
        out.mkdir(parents=True);(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
    for epoch in range(first,5):
        seen=set();weighted={k:0. for k in ['bce','kd','total']};begin=time.perf_counter()
        torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize()
        for ids,batch in grouped_batches(corpus,bank,epoch,a.seed,a.batch_size,'cuda'):
            if len(set(ids))!=len(ids) or seen.intersection(ids) or not set(ids)<=expected:
                raise ValueError('Duplicate/unknown training samples')
            losses=trainer.step(batch);seen.update(ids)
            for k in weighted:weighted[k]+=len(ids)*losses[k]
        if seen!=expected:raise ValueError('Missing examples; epoch will not be marked complete')
        torch.cuda.synchronize()
        row=dict(epoch=epoch+1,examples=len(seen),seconds=time.perf_counter()-begin,
            peak_gpu_bytes=torch.cuda.max_memory_allocated(),**{k:v/len(seen) for k,v in weighted.items()})
        history.append(row)
        rng=np.random.get_state()
        checkpoint=dict(epoch=epoch+1,model=student.state_dict(),optimizer=trainer.optimizer.state_dict(),
            configs=student_info['config'],protocol=protocol,history=history,torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all(),numpy_rng=(rng[0],rng[1].tolist(),*rng[2:]),python_rng=random.getstate())
        # Atomic replacement retains a resumable state without five redundant
        # optimizer copies per recording on the constrained local filesystem.
        torch.save(checkpoint,out/'latest.pt.tmp');(out/'latest.pt.tmp').replace(out/'latest.pt')
        (out/'epochs.json').write_text(json.dumps(history,indent=2));print(json.dumps(row),flush=True)
    (out/'completion.json').write_text(json.dumps(dict(status='completed_five_qualified_epochs',
        epochs=5,examples=5*len(expected),checkpoint_sha256=digest(out/'latest.pt'),
        original_paper_training_complete=False,scope=protocol['scope']),indent=2))


if __name__=='__main__':main()
