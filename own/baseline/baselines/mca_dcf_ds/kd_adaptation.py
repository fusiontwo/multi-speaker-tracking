"""Executable MCA Eqs.15--16 training, with explicit teacher and data provenance.

Architecture construction and feature extraction belong to the pinned author
adapters. This trainer never invents a teacher, replaces missing labels by zeros,
or treats a component smoke test as the paper's five-epoch training experiment.
"""
from pathlib import Path
import json
import random
import time
import numpy as np
import torch
from .components import distillation


def validate_batch(batch):
    if set(batch) != {'fbank','ivectors','initial_activity','labels'}:
        raise ValueError('FBANK, real enrollment, initial activity and separate labels required')
    f, e, p, y = [batch[k] for k in ['fbank','ivectors','initial_activity','labels']]
    if f.ndim != 3:
        raise ValueError('Expected batch,frequency,time FBANK')
    b, _, t = f.shape
    if f.shape[1:] != (40,800) or e.shape != (b,4,100) or p.shape != (b,4,t) or y.shape != p.shape:
        raise ValueError('Original four-stream / 800-frame NSD input dimensions required')
    if not all(torch.isfinite(x).all() for x in [f,e,p,y]):
        raise ValueError('Nonfinite training batch')
    if any(torch.any((x<0)|(x>1)) for x in [p,y]):
        raise ValueError('Activity/target probabilities required')
    return f,e,p,y


class KDAdaptation:
    def __init__(self, student, teacher, learning_rate=1e-5, alpha=.005):
        if student is teacher or not 0<=alpha<=1 or learning_rate<=0:
            raise ValueError('Independent teacher/student and valid hyperparameters required')
        student_storage={p.data_ptr() for p in student.parameters()}
        if any(p.data_ptr() in student_storage for p in teacher.parameters()):
            raise ValueError('Teacher and student must not share parameters')
        self.student=student;self.teacher=teacher;self.alpha=alpha
        teacher.requires_grad_(False).eval()
        self.optimizer=torch.optim.Adam(student.parameters(),lr=learning_rate)

    def step(self,batch):
        f,e,p,y=validate_batch(batch)
        self.student.train();self.teacher.eval();self.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            teacher_probability=self.teacher(f,e,p).sigmoid()
        logits=self.student(f,e,p)
        if not torch.isfinite(logits).all() or not torch.isfinite(teacher_probability).all():
            raise FloatingPointError('Nonfinite original model prediction')
        losses=distillation(logits,teacher_probability,y,alpha=self.alpha)
        losses['total'].backward()
        grads=[v.grad for v in self.student.parameters() if v.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            self.optimizer.zero_grad(set_to_none=True)
            raise FloatingPointError('Missing/nonfinite student gradients')
        if any(p.grad is not None for p in self.teacher.parameters()):
            raise RuntimeError('Teacher gradient leakage')
        self.optimizer.step()
        return {k:float(v.detach()) for k,v in losses.items()}

    def fit(self, epoch_batches, output, provenance, epochs=5, seed=2026):
        """Consume every supplied batch each epoch and save resumable state.

        epoch_batches(epoch) must return an iterable with the full declared
        corpus. Metadata is mandatory and remains a claim supplied by the
        caller; this routine cannot certify authorship of a teacher checkpoint.
        """
        required={'teacher_checkpoint_sha256','student_checkpoint_sha256','training_data_sha256',
                  'teacher_training_source','feature_provenance','split_policy','expected_examples_per_epoch','scope'}
        if required-set(provenance) or any(provenance[k] is None for k in required):
            raise ValueError('Complete checkpoint, teacher-training, data and split provenance required')
        if epochs < 1 or provenance['expected_examples_per_epoch'] < 1:
            raise ValueError('Positive epochs and actual corpus size required')
        out=Path(output);out.mkdir(parents=True,exist_ok=False)
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        (out/'protocol.json').write_text(json.dumps(dict(epochs=epochs,seed=seed,alpha=self.alpha,
            learning_rate=self.optimizer.param_groups[0]['lr'],provenance=provenance),indent=2))
        rows=[]
        for epoch in range(epochs):
            total=0;weighted={k:0. for k in ['bce','kd','total']};begin=time.perf_counter()
            for batch in epoch_batches(epoch):
                losses=self.step(batch);n=len(batch['fbank']);total+=n
                for key in weighted:weighted[key]+=n*losses[key]
            if total!=provenance['expected_examples_per_epoch']:
                raise ValueError('Incomplete/duplicate epoch: sample count differs from declared corpus')
            row=dict(epoch=epoch+1,examples=total,seconds=time.perf_counter()-begin,
                     **{k:v/total for k,v in weighted.items()})
            rows.append(row)
            # RNG and optimizer state allow an exact continuation boundary.
            torch.save(dict(epoch=epoch+1,model=self.student.state_dict(),optimizer=self.optimizer.state_dict(),
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                numpy_rng=np.random.get_state(),python_rng=random.getstate(),provenance=provenance),out/f'epoch_{epoch+1:02d}.pt')
            (out/'epochs.json').write_text(json.dumps(rows,indent=2))
        (out/'completion.json').write_text(json.dumps(dict(epochs=epochs,examples=total*epochs,
            status='completed_declared_training_corpus',scope=provenance['scope']),indent=2))
        return rows
