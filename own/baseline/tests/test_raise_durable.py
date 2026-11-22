import importlib
import json
from pathlib import Path

import pytest

durable = importlib.import_module('baselines.raise.durable')
benchmark = importlib.import_module('baselines.raise.benchmark')


def callbacks(route='IMAGINE', raw='["bell", "engine"]', energy=.1):
    calls=[]
    def result(name, value):
        calls.append(name)
        return value, []
    return calls, dict(
        router=lambda:result('router',dict(route=route)),
        validate=lambda:result('validate',dict(raw=raw)),
        generate=lambda i,p:result('generate',dict(prompt=p,index=i)),
        describe=lambda:result('describe',dict(raw='bell')),
        extract=lambda description:result('extract',dict(rms=energy)),
        answer=lambda route,evidence:result('answer',dict(answer={'route':route,'evidence':len(evidence)})))


def test_successful_router_and_generated_evidence_are_not_reexecuted_on_resume(tmp_path):
    calls, functions = callbacks()
    store=durable.StageStore(tmp_path,'protocol')
    first=durable.route_workflow(store,functions,{'id':'real_input'},['a','b'])
    count=len(calls)
    second=durable.route_workflow(store,functions,{'id':'real_input'},['a','b'])
    assert first==second and len(calls)==count
    assert first['effective_route']=='IMAGINE' and first['answer']['evidence']==2
    assert calls==['router','validate','generate','generate','answer']


def test_runtime_failure_is_not_an_algorithmic_direct_fallback(tmp_path):
    calls, functions=callbacks()
    def fails(*args):
        raise RuntimeError('private request detail must never enter receipt')
    functions['generate']=fails
    with pytest.raises(RuntimeError):
        durable.route_workflow(durable.StageStore(tmp_path,'p'),functions,{},['a','b'])
    assert 'answer' not in calls
    evidence=json.loads((tmp_path/'reference_0_attempt_0000.json').read_text())
    assert evidence['status']=='failed' and evidence['exception_type']=='RuntimeError'
    assert 'private' not in json.dumps(evidence)
    assert not (tmp_path/'reference_0.json').exists()


def test_retry_preserves_failures_and_does_not_repeat_paid_route(tmp_path):
    calls, functions=callbacks()
    original=functions['generate']
    def fails(*args):raise MemoryError('fixture OOM')
    functions['generate']=fails
    store=durable.StageStore(tmp_path,'p')
    with pytest.raises(MemoryError):durable.route_workflow(store,functions,{},['a','b'])
    functions['generate']=original
    result=durable.route_workflow(store,functions,{},['a','b'])
    assert calls.count('router')==1 and calls.count('validate')==1
    assert result['effective_route']=='IMAGINE'
    assert json.loads((tmp_path/'reference_0_attempt_0000.json').read_text())['status']=='failed'
    assert json.loads((tmp_path/'reference_0_attempt_0001.json').read_text())['status']=='completed'


@pytest.mark.parametrize('raw,reason',[('invalid','invalid_candidate_json'),
    ('["bell",null]','candidate_maps_to_NONE'),('["bell"]','candidate_count_or_type')])
def test_only_candidate_rejections_fall_back(tmp_path,raw,reason):
    calls, functions=callbacks(raw=raw)
    result=durable.route_workflow(durable.StageStore(tmp_path,'p'),functions,{},['a','b'])
    assert result['effective_route']=='DIRECT' and result['fallback_reason']==reason
    assert 'generate' not in calls


@pytest.mark.parametrize('energy,effective',[(.009,'DIRECT'),(.01,'EXTRACT')])
def test_energy_boundary_is_literal(tmp_path,energy,effective):
    _, functions=callbacks(route='EXTRACT',energy=energy)
    result=durable.route_workflow(durable.StageStore(tmp_path,'p'),functions,{},['a','b'])
    assert result['effective_route']==effective


def test_changed_waveform_cannot_be_silently_reused(tmp_path):
    artifact=tmp_path/'waveform.bin';artifact.write_bytes(b'original')
    store=durable.StageStore(tmp_path/'stages','p')
    store.run('stage',{},lambda:({'path':str(artifact)},[artifact]))
    artifact.write_bytes(b'changed')
    with pytest.raises(ValueError,match='artifact changed'):
        store.run('stage',{},lambda:({},[]))


def test_changed_input_or_protocol_invalidates_resume(tmp_path):
    store=durable.StageStore(tmp_path,'p')
    store.run('router',{'input':1},lambda:({'route':'DIRECT'},[]))
    with pytest.raises(ValueError):store.run('router',{'input':2},lambda:({},[]))
    with pytest.raises(ValueError):durable.StageStore(tmp_path,'other').run('router',{'input':1},lambda:({},[]))


def test_answer_key_is_rejected_from_inference_plan():
    row=dict(id='a',audio_path='a.wav',audio_sha256='a',question='Sound?',
             choices=['a','b'],duration_seconds=1)
    benchmark.validate_plan([row])
    benchmark.validate_plan([dict(row,choices=['a','b',''])])
    with pytest.raises(ValueError,match='answer-bearing'):
        benchmark.validate_plan([dict(row,answer='a')])
    with pytest.raises(ValueError,match='duplicate'):
        benchmark.validate_plan([row,row])
