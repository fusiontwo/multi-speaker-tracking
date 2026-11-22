import copy
import torch
import pytest
from baselines.mca_dcf_ds.kd_adaptation import KDAdaptation,validate_batch


class AnalyticalModel(torch.nn.Module):
    def __init__(self):
        super().__init__();self.logit=torch.nn.Parameter(torch.tensor(.2))
        self.bn=torch.nn.BatchNorm1d(40)
    def forward(self,f,e,p):
        # Test BN immutability in the teacher, not any surrogate baseline.
        self.bn(f)
        return self.logit.expand_as(p)


def batch():
    return dict(fbank=torch.ones(1,40,800),ivectors=torch.ones(1,4,100),
                initial_activity=torch.zeros(1,4,800),labels=torch.ones(1,4,800))


def test_literal_kd_gradient_and_frozen_teacher_state():
    student=AnalyticalModel();teacher=copy.deepcopy(student)
    old={k:v.clone() for k,v in teacher.state_dict().items()}
    trainer=KDAdaptation(student,teacher)
    w=teacher.logit.detach().sigmoid();p=student.logit.detach().sigmoid()
    expected=(1-.005)*(p-1)-.005*w*(1-p)
    loss=trainer.step(batch())
    torch.testing.assert_close(student.logit.grad,expected)
    assert student.logit.item()>.2 and loss['bce']>0
    for k,v in teacher.state_dict().items():torch.testing.assert_close(v,old[k],rtol=0,atol=0)
    assert not teacher.training and teacher.logit.grad is None


def test_reject_shared_teacher_and_invalid_target():
    m=AnalyticalModel()
    with pytest.raises(ValueError):KDAdaptation(m,m)
    b=batch();b['labels'][0,0,0]=float('nan')
    with pytest.raises(ValueError):validate_batch(b)
