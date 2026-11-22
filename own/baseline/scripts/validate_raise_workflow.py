"""Verify real workflow receipts, preserved failures and explicit incomplete scope."""
from datetime import datetime, timezone
import importlib
import json
from pathlib import Path
import re

import numpy as np
import soundfile as sf

from evaluation.io import digest, read_jsonl


def main():
    evidence={}
    def read(path):
        path=Path(path);evidence[str(path)]=digest(path)
        return json.loads(path.read_text())
    successful=['raise_imagine_cohort_prepare','raise_imagine_cohort_run','raise_imagine_cohort_score',
        'raise_imagine_structured_prepare','raise_imagine_structured_resume','raise_imagine_structured_score',
        'raise_imagine_cached_resume','raise_full_mmar_v2_prepare','raise_full_mmau_v2_prepare',
        'raise_workflow_all_tests','remaining_assets_renewed']
    for name in successful:
        r=read(f'results/logs/{name}_receipt.json')
        assert r['status']=='completed' and r['returncode']==0,name
        evidence[f'results/logs/{name}.log']=digest(f'results/logs/{name}.log')
    failure=read('results/logs/raise_imagine_structured_run_receipt.json')
    assert failure['status']=='failed' and failure['returncode']!=0
    test_log=Path('results/logs/raise_workflow_all_tests.log')
    count=int(re.search(r'(\d+) passed',test_log.read_text()).group(1))
    assert count>=137
    snapshot=read('results/logs/raise_benchmark_v1_source_snapshot.json')
    old_root=Path(snapshot['repository'])
    old=read('results/metrics/raise_imagine_cohort/protocol.json')
    for path,expected in old['source_hashes'].items():
        assert digest(old_root/path)==expected
    old_done=read('results/metrics/raise_imagine_cohort/completion.json')
    old_summary=read('results/metrics/raise_imagine_cohort/summary.json')
    assert old_done['items']==3 and not old_done['full_public_cohort']
    assert old_summary['effective_route_counts']=={'DIRECT':3,'IMAGINE':0,'EXTRACT':0}
    root=Path('results/metrics/raise_imagine_structured')
    protocol=read(root/'protocol.json');completion=read(root/'completion.json')
    summary=read(root/'summary.json')
    environment=read(root/'runtime_environment.json')
    assert environment['launcher_sha256']==digest('scripts/run_raise_benchmark.py')
    for path,expected in protocol['source_hashes'].items():
        assert digest(path)==expected,path
        evidence[path]=expected
    assert completion['protocol_sha256']==digest(root/'protocol.json')
    assert completion['predictions_sha256']==digest(root/'predictions.jsonl')
    assert completion['items']==1 and not completion['actual_semantic_router']
    assert not completion['full_public_cohort'] and not completion['original_paper_reproduction']
    prediction=read(root/'questions/0000/prediction.json')
    assert prediction['requested_route']==prediction['effective_route']=='IMAGINE'
    assert prediction['fallback_reason'] is None and prediction['unfinished_stage_attempts']==0
    qdir=root/'questions/0000'
    for name,expected in prediction['stage_receipt_hashes'].items():
        assert digest(qdir/name)==expected
        evidence[str(qdir/name)]=expected
    raw=read(qdir/'candidate_validation.json')['result']['raw']
    row=read_jsonl(root/'inference_plan.jsonl')[0]
    parser=importlib.import_module('baselines.raise.structured_candidates').parse
    descriptions,reason=parser(raw,len(row['choices']),row['choices'])
    assert reason is None and len(descriptions)==4
    for index,description in enumerate(descriptions):
        stage=read(qdir/f'reference_{index}.json')
        result=stage['result'];assert result['prompt']==description
        assert digest(result['path'])==result['sha256']
        waveform,rate=sf.read(result['path'],dtype='float32',always_2d=True)
        assert waveform.shape==(220500,2) and rate==44100 and np.isfinite(waveform).all()
        assert sf.info(result['path']).subtype=='FLOAT'
        evidence[result['path']]=result['sha256']
    answer=read(qdir/'answer.json')['result']
    assert answer['calls'][-1]['audio_count']==5
    failed=read(qdir/'reference_0_attempt_0000.json')
    assert failed['status']=='failed' and failed['exception_type']=='ModuleNotFoundError'
    assert prediction['failed_stage_attempts']==1
    before=read('results/logs/raise_imagine_before_cached_resume.json')
    for path,expected in before.items():
        assert digest(path)==expected,'Cached resumption changed '+path
        evidence[path]=expected
    preflights=[]
    for dataset in ['mmar','mmau']:
        directory=Path(f'results/metrics/raise_full_{dataset}_v2')
        plan=read(directory/'protocol.json')
        assert plan['profile']=='full_agent_reconstruction' and plan['component_route'] is None
        assert plan['sample_count']==1000 and not (directory/'completion.json').exists()
        assert digest(directory/'inference_plan.jsonl')==plan['plan_sha256']
        assert len(read_jsonl(directory/'inference_plan.jsonl'))==1000
        evidence[str(directory/'inference_plan.jsonl')]=plan['plan_sha256']
        for path,expected in plan['source_hashes'].items():assert digest(path)==expected
        records=sorted(directory.glob('preflight_*.json'));assert records
        preflight=read(records[-1]);preflights.append(preflight)
        assert preflight['status']=='blocked' and preflight['checked_items']==1000
        assert preflight['failures']==['OPENAI_API_KEY absent; original GPT router cannot execute']
    release=read('results/logs/remaining_assets_renewed/audit.json')
    for record in release['checks']:
        if record.get('path'):
            assert digest(record['path'])==record['sha256']
            evidence[record['path']]=record['sha256']
    result=dict(status='verified_real_IMAGINE_and_durable_workflow_not_full_RAISE',
        created_utc=datetime.now(timezone.utc).isoformat(),unit_tests=count,
        completed_IMAGINE_cases=1,generated_references=4,joint_Qwen_audio_inputs=5,
        strict_correct=summary['strict_correct'],author_correct=summary['author_correct'],
        historical_strict_format_cases=3,historical_strict_format_fallbacks=3,
        preserved_execution_failures=prediction['failed_stage_attempts'],
        cached_resume_byte_identical_files=len(before),
        full_agent_prepared_questions=2000,full_agent_completed_questions=0,
        full_agent_blocker='No local GPT-4o-mini authentication',
        measured_stage_seconds=summary['measured_stage_seconds_including_retries'],
        peak_gpu_allocated_bytes=summary['peak_gpu_allocated_bytes'],
        original_RAISE_reproduction=False,full_seven_baseline_completion=False,
        scientific_scope='Previously exposed software fixture; no new population Observation or full benchmark accuracy',
        validator_sha256=digest(__file__),source_result_hashes=evidence)
    Path('results/logs/raise_workflow_validation.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='source_result_hashes'},indent=2))


if __name__=='__main__':main()
