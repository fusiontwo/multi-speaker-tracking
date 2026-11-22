import numpy as np
import torch
from baselines.mca_dcf_ds.kd_adaptation import validate_batch
from experiments import mca_reconstructed_teacher as teacher


def test_teacher_supervision_keeps_overlap_and_original_enrollment(monkeypatch):
    labels=np.zeros((2,800),np.float32);labels[0,:500]=1;labels[1,350:]=1
    vectors=np.stack([np.full(100,13,np.float32),np.full(100,17,np.float32)])
    contents=dict(initial_activity=labels,ivectors=vectors,fbank=np.arange(800*40,dtype=np.float32).reshape(800,40))
    monkeypatch.setattr(teacher,'arrays',lambda _:contents)
    bank=np.arange(6*100,dtype=np.float32).reshape(6,100)
    item=dict(key='train/example',index=4)
    v=teacher.window(item,0,bank,2026)
    for k,b in teacher.window(item,0,bank,2026).items():np.testing.assert_array_equal(b,v[k])
    validate_batch({k:torch.from_numpy(z)[None] for k,z in v.items()})
    np.testing.assert_array_equal(v['labels'][:2],labels)
    assert v['initial_activity'][:,350:500].sum()==0
    np.testing.assert_array_equal(v['initial_activity'][:2,:350],labels[:,:350])
    np.testing.assert_array_equal(v['ivectors'][:2],vectors)
    assert len(set(map(tuple,v['ivectors'][2:])))==2 and all(tuple(z) in set(map(tuple,bank)) for z in v['ivectors'][2:])
    np.testing.assert_array_equal(v['fbank'],contents['fbank'].T)


def test_numpy_optimizer_rng_roundtrips_restricted_checkpoint(tmp_path):
    seed=np.random.RandomState(2026);state=seed.get_state();portable=(state[0],state[1].tolist(),*state[2:])
    torch.save({'state':portable},tmp_path/'optimizer.pt')
    restored=np.random.RandomState(1);restored.set_state(torch.load(tmp_path/'optimizer.pt',weights_only=True)['state'])
    np.testing.assert_array_equal(restored.randint(100,size=5),seed.randint(100,size=5))
