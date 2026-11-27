"""Compare the same authentic four-question batch in both GPU environments, including recorded token tensors."""
import argparse
import math
import re
from pathlib import Path
from dixtral_qa_native import audit_completed_groups, base, root, pilot, plan, read, sha, write, validate, check_evaluation, resident_oom, certified_staging


def compare_completed():
    groups, _ = plan()
    roles = ['primary', 'independent']
    audits = [audit_completed_groups(role, groups) for role in roles]
    count = min(len(a['groups']) for a in audits)
    assert count > 0 and audits[0]['environment'] != audits[1]['environment']
    comparisons = []
    for a, b in zip(audits[0]['groups'][:count], audits[1]['groups'][:count], strict=True):
        assert a['group'] == b['group'] and a['batch_starts'] == b['batch_starts']
        dirs = [root/'outputs'/p/a['group'] for p in ('dixtral-native-qa','dixtral-native-qa-independent')]
        manifests = [read(d/'subset.json') for d in dirs]
        assert manifests[0] == manifests[1]
        settings = [read(d/'runtime.json') for d in dirs]
        for key in ('code','checkpoint','configuration','device','inputs','packages'):
            assert settings[0][key] == settings[1][key], key
        assert settings[0]['device'] == 'cuda'
        predictions = [read(d/'decode/test/qa_results.json') for d in dirs]
        different = [s+i for s in a['batch_starts'] for i in range(4)]
        different = [index for index, x, y in zip(different, *predictions, strict=True) if x != y]
        comparisons.append(dict(group=a['group'], primary=a, independent=b, subset_sha256=sha(dirs[0]/'subset.json'),
                                placement=['audio-blocks' if 'audio_block_placement_sha256' in v
                                           else v.get('decoder_placement','native') for v in settings],
                                raw_recordings=manifests[0]['raw_recordings'], differing_question_indices=different))
    questions = sum(4*len(g['primary']['batch_starts']) for g in comparisons)
    result = dict(questions=questions, environments=[a['environment'] for a in audits], groups=comparisons,
                  differing_questions=sum(len(g['differing_question_indices']) for g in comparisons))
    dest=base/'evidence/inputs'/f'dixtral-native-qa-paired-{questions}.json'
    write(dest,result)
    print(dest, result['differing_questions'], [(g['primary']['seconds'],g['independent']['seconds']) for g in comparisons])


def capacity_attempts(index):
    group, = [g for g in plan()[0] if g[0]==index]
    records = {}
    for role, env in [('dixtral-native-qa','dixtral-gpu'),('dixtral-native-qa-independent','dixtral-independent')]:
        folder = root/'outputs'/role
        current = folder/f'group-{index:05d}'
        archived = folder/'resident-oom-attempts'/current.name
        python = root/'env'/env/'bin/python'
        records[role] = dict(environment=str(python),cutset_sha256=sha(current/'reference.jsonl.gz'))
        if archived.exists():
            assert resident_oom(archived,group,python)
            assert read(archived/'subset.json')==read(current/'subset.json')
            assert sha(archived/'reference.jsonl.gz')==records[role]['cutset_sha256']
            log=(archived/'decode.log').read_text()
            batches = re.findall(r'(\d+)/(\d+) \[',log)
            finished,total = map(int,batches[-1])
            assert total==len(group) and finished<len(group)
            error, = re.findall(r'^torch.OutOfMemoryError: (.+)$',log,re.M)
            records[role].update(log_sha256=sha(archived/'decode.log'),error=error,
                execution_sha256=sha(archived/'execution.json'),completed_batches_in_failed_attempt=finished,
                first_unfinished_batch=group[finished])
        if (current/'completed.json').is_file():
            result,_=validate(current,group,python)
            assert result==read(current/'completed.json')
            assert read(current/'execution.json').get('resident_failure_sha256')==records[role].get('execution_sha256')
            audio_only='audio_block_placement_sha256' in read(current/'runtime.json')
            placement=current/('audio-block-placement.json' if audio_only else 'decoder-placement.json')
            observed=read(placement)
            if audio_only:
                assert observed['environment']==str(python) and observed['decoder_blocks_staged']==0
                assert observed['implementation_sha256']==sha(base/'recipes/dixtral_stage_audio_blocks.py')
            else:
                assert observed['python']==str(python) and observed['placement']=='staged'
                assert observed['implementation_sha256']==sha(base/'recipes/dixtral_decoder_offload.py')
            assert len(observed['batches'])==len(group)
            assert all(b[k]['shape'][0]==4 for b in observed['batches'] for k in ('tokens','labels'))
            result_key='recovery' if archived.exists() else 'completed_without_resident_failure'
            records[role][result_key]=dict(receipt=result,execution_sha256=sha(current/'execution.json'),
                placement_sha256=sha(placement),batches=[{k:v[k] for k in ('tokens','labels')} for v in observed['batches']],
                allocated_bytes=observed['peak_allocated_bytes'],reserved_bytes=observed['peak_reserved_bytes'])
    a,b = records.values()
    assert a['cutset_sha256']==b['cutset_sha256'] and a['environment']!=b['environment']
    check=dict(batch_starts=group,placement_control_sha256=certified_staging(),runs=records)
    assert any('first_unfinished_batch' in record for record in records.values())
    left,right=(r.get('recovery',r.get('completed_without_resident_failure')) for r in (a,b))
    if left and right:
        check['paired_recovery']=dict(same_answers=left['receipt']['predictions_sha256']==right['receipt']['predictions_sha256'],
            same_token_and_label_tensors=left['batches']==right['batches'],
            tensor_elements_including_prompt_and_padding={k:sum(math.prod(v[k]['shape']) for v in left['batches']) for k in ('tokens','labels')})
    target=base/'evidence/inputs'/f'dixtral-resident-capacity-{index}.json'
    write(target,check)
    print(target,[r.get('first_unfinished_batch') for r in (a,b)],flush=True)


def inspect(native_control):
    inputs=base/'evidence/inputs'
    histories=[(root/'outputs/dixtral-native-qa/group-01428','dixtral-gpu'),
               (root/'outputs/dixtral-qa-placement-1428-v3','dixtral-independent')]
    if native_control:
        histories.append((root/'outputs/dixtral-native-control-1428-tokens','dixtral-independent'))
    native=root/'outputs/dixtral-native-qa-independent/group-01428'
    output=sha(native/'decode/test/qa_results.json')
    subset=read(native/'subset.json')
    assert all(sha(Path(v['path']))==v['sha256'] for v in subset['raw_recordings'].values())
    runs=[]
    for i,(folder,env) in enumerate(histories):
        python=root/'env'/env/'bin/python'
        record,_=validate(folder,[pilot],python)
        assert read(folder/'subset.json')==subset and record['predictions_sha256']==output
        log=read(folder/'decoder-placement.json')
        assert log['python']==str(python) and log['placement']==('native-control' if i==2 else 'staged')
        assert len(log['batches'])==1
        runs.append(dict(environment=env,placement=log['placement'],folder=str(folder),inputs_sha256=sha(folder/'reference.jsonl.gz'),
                         answers_sha256=output,tensors=log['batches'][0],receipt_sha256=sha(folder/'decoder-placement.json'),
                         evaluation=check_evaluation(folder/'decode.log',4,4)))
    assert all(r['tensors']==runs[0]['tensors'] for r in runs)
    result=dict(original_questions=4,raw_recordings=subset['raw_recordings'],published_configuration='decode_qa/qa_ft',
                release_answers_sha256=output,native_generation_tensor_comparison=native_control,
                independent_staged_environments=True,runs=runs)
    dest=inputs/('dixtral-native-staged-token-control.json' if native_control else 'dixtral-staged-paired-raw.json')
    write(dest,result)
    print(result['release_answers_sha256'],runs[0]['tensors'],[r['evaluation']['elapsed_seconds'] for r in runs],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--with-native-control',action='store_true')
    modes.add_argument('--completed-groups',action='store_true')
    modes.add_argument('--capacity-group',type=int)
    args=p.parse_args()
    if args.capacity_group is not None:
        capacity_attempts(args.capacity_group)
    elif args.completed_groups:
        compare_completed()
    else:
        inspect(args.with_native_control)
