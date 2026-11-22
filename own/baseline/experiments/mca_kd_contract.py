"""One optimizer update on real original NSD inputs; not adaptation training.

Both independent networks strictly load the public SC checkpoint. This verifies
the full architecture/optimizer/frozen-teacher path only; it does not pretend
that this checkpoint is the paper's specially trained KD teacher.
"""
from pathlib import Path
import json
import time
import hashlib
import numpy as np
import torch
from evaluation.io import digest
from baselines.mca_dcf_ds.upstream import load_predecessor_nsd
from baselines.mca_dcf_ds.kd_adaptation import KDAdaptation


def state_hash(model):
    h=hashlib.sha256()
    for key,value in sorted(model.state_dict().items()):
        h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def main():
    out=Path('results/metrics/mca_kd_contract');out.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(2026);np.random.seed(2026);torch.set_num_threads(4)
    source=Path('results/metrics/nsd_full_cohort/dev/000/nsd/windows.npz')
    metadata=source.with_suffix('.json');meta=json.loads(metadata.read_text())
    if meta['conditioning']!='estimated':raise ValueError('No GT-conditioned contract data')
    x=np.load(source)
    # Preserve actual model dimensions and real enrollment. Labels here are
    # explicit initialization pseudo-labels, not simulated-clean truth.
    batch={k:torch.as_tensor(x[k][:1],device='cuda',dtype=torch.float32)
           for k in ['fbank','ivectors','initial_activity']}
    batch['labels']=batch['initial_activity'].clone()
    checkpoint='checkpoints/dcf_ds/SC_DCF_DS.model'
    student,provenance=load_predecessor_nsd(checkpoint)
    teacher,_=load_predecessor_nsd(checkpoint)
    teacher_before=state_hash(teacher);student_before=state_hash(student)
    trainer=KDAdaptation(student,teacher)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();begin=time.perf_counter()
    losses=trainer.step(batch)
    torch.cuda.synchronize();seconds=time.perf_counter()-begin
    after_teacher=state_hash(teacher);after_student=state_hash(student)
    assert teacher_before==after_teacher and student_before!=after_student
    result=dict(status='completed_full_architecture_real_input_optimizer_contract_only',
        full_adaptation_training=False,teacher_role='SC checkpoint copy for gradient contract; NOT original MCA teacher',
        actual_training_examples=1,optimizer_updates=1,seed=2026,learning_rate=1e-5,alpha=.005,
        input_shapes={k:list(v.shape) for k,v in batch.items()},
        labels='Estimated SC initialization pseudo-labels from first real development window, explicitly not synthesis labels',
        input_path=str(source),input_sha256=digest(source),metadata_sha256=digest(metadata),
        original_model_state_tensors=provenance['state_tensors'],checkpoint_sha256=provenance['checkpoint_sha256'],
        student_before=student_before,student_after=after_student,teacher_before=teacher_before,teacher_after=after_teacher,
        teacher_unchanged=True,student_changed=True,losses=losses,seconds=seconds,
        peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
        source_hashes={p:digest(p) for p in [__file__,'baselines/mca_dcf_ds/kd_adaptation.py','baselines/mca_dcf_ds/components.py']},
        limitation='No five-epoch paper adaptation, no independent RTM/MC or training-set-simulation teacher. No accuracy claim or trained baseline checkpoint produced.')
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
