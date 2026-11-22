from pathlib import Path
import json
import sys
from scripts import serial_experiments as queue


def test_admission_and_inflight_reserves():
    healthy=dict(ram_free_gib=25,swap_free_gib=3,disk_free_gib=5,shm_free_gib=8,gpu_c=40,gpu_free_gib=10)
    assert queue.reasons(healthy,True,True)==[]
    assert queue.reasons({**healthy,'ram_free_gib':11},True,True)==['ram_free_gib']
    assert queue.reasons({**healthy,'gpu_free_gib':2},False,True)==[]
    assert 'temperature' in queue.reasons({**healthy,'gpu_c':85},False,True)
    pressure={**healthy,'swap_free_gib':.001,'ram_free_gib':5.72}
    assert set(queue.reasons(pressure,False,False))=={'ram_free_gib','swap_free_gib'}


def test_pressure_stops_only_test_job_and_withholds_completion(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'LOG',tmp_path)
    monkeypatch.setattr(queue,'sample',lambda:dict(ram_free_gib=7,swap_free_gib=7,disk_free_gib=5,shm_free_gib=20))
    marker=tmp_path/'late'
    job=dict(name='fixture',argv=[sys.executable,'-c','import sys,time,pathlib; time.sleep(4); pathlib.Path(sys.argv[1]).touch()',str(marker)],outputs=[str(marker)])
    result,detail=queue.run(job,'fixture')
    assert result=='pressure' and 'ram_free_gib' in detail and not marker.exists()
    assert json.loads((tmp_path/'telemetry.jsonl').read_text())['unsafe']==['ram_free_gib']


def test_zero_exit_requires_native_output(tmp_path,monkeypatch):
    monkeypatch.setattr(queue,'LOG',tmp_path)
    monkeypatch.setattr(queue,'sample',lambda:dict(ram_free_gib=27,swap_free_gib=7,disk_free_gib=5,shm_free_gib=20))
    marker=tmp_path/'receipt'
    job=dict(name='fixture',argv=[sys.executable,'-c','pass'],outputs=[str(marker)])
    assert queue.run(job,'fixture')==('failed','missing_native_receipt')
    job['argv']=[sys.executable,'-c','import sys,pathlib;pathlib.Path(sys.argv[1]).touch()',str(marker)]
    assert queue.run(job,'fixture')==('complete',0)


def test_cue_removal_preserves_unmodified_coordinate():
    import torch
    from experiments.spatialnet_representation_ablation import intervene_features
    z=torch.polar(torch.tensor([[[1.,2.,3.],[2.,3.,4.]]]),torch.tensor([[[.1,.3,.5],[-.4,.6,1.]]]))
    x=torch.view_as_real(z).flatten(-2)
    def complex_result(action):
        return torch.view_as_complex(intervene_features(x,action).reshape(*z.shape,2).contiguous())
    ipd=complex_result('remove_IPD');ild=complex_result('remove_ILD')
    assert torch.allclose(ipd.abs(),z.abs()) and torch.allclose(ipd.angle(),z.angle()[...,:1].expand_as(z.real))
    assert torch.allclose(ild.angle(),z.angle()) and torch.allclose(ild.abs(),z.abs()[...,:1].expand_as(z.real))
    assert torch.equal(ipd[...,0],z[...,0]) and torch.equal(ild[...,0],z[...,0])


def test_recovered_source_is_checked_before_cache(tmp_path,monkeypatch):
    from hashlib import sha256
    from baselines.spatialnet import verified_source as v
    monkeypatch.setattr(v,'DATA',tmp_path)
    content=b'original sample bytes'
    rows=[dict(id='1-2-3',role='train')]
    source=v.VerifiedSpeech(rows,'dataset','revision',{'1-2-3':(sha256(content).hexdigest(),len(content))})
    monkeypatch.setattr(source,'viewer',lambda _:b'x'*len(content))
    import pytest
    with pytest.raises(ValueError,match='OpenSLR member differs'):
        source.fetch(0)
    assert not source.cache
    monkeypatch.setattr(source,'viewer',lambda _:content)
    assert source[0].read()==source.fetch(0)==content
    assert source.read_counts['verified_rows']==source.read_counts['verified_memory']==1
