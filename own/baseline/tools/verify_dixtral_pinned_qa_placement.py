"""Compare native 2.10 CUDA decoding and audio staging with the original four NSF-QA items."""
import fcntl
import os
import subprocess

from dixtral_qa_native import base, check_evaluation, inputs, pilot, prepare_batches, qa_paths, read, root, sha, validate, write


def sample(folder, python, starts):
    receipt, rows = validate(folder, starts, python)
    assert receipt['device']=='cuda'
    runtime = read(folder/'runtime.json')
    name = 'audio-block-placement.json' if 'audio_block_placement_sha256' in runtime else 'decoder-placement.json'
    trace = read(folder/name)
    tensor, = trace['batches']
    if name=='decoder-placement.json':
        assert trace['placement']=='native-control' and trace['audio_blocks']==trace['decoder_blocks']==0
    return dict(runtime_sha256=sha(folder/'runtime.json'),python=str(python),cutset_sha256=sha(folder/'reference.jsonl.gz'),
                trace_sha256=sha(folder/name),tensors={k:tensor[k] for k in ('tokens','labels')},
                prediction_sha256=receipt['predictions_sha256'],answer_count=len(rows),
                evaluation=check_evaluation(folder/'decode.log', len(rows),4))


def main():
    work = root/'outputs/dixtral-qa-torch210-placement'
    work.mkdir(exist_ok=True)
    controls={}
    # Canonical writers reserve the device themselves. Never reserve it while
    # waiting for a full-split writer to publish its first group.
    for independent in (False,True):
        folder, python = qa_paths(independent,True)
        role='independent' if independent else 'primary'
        part=folder/f'group-{pilot:05d}'
        if not (part/'completed.json').exists():
            cmd=[python, '-u', base/'tools/dixtral_qa_native.py',role,'--pinned-runtime','--pilot-only']
            subprocess.run(list(map(str,cmd)),cwd=base,check=True)
        controls[role]=sample(part,python,[pilot])
        check,_=validate(part,[pilot],python)
        assert check==read(part/'completed.json')
    with (root/'large-gpu.lock').open('a') as gpu:
        fcntl.flock(gpu,fcntl.LOCK_EX)
        stage=work/'audio-staged'
        _, python = qa_paths(True,True)
        prepare_batches(stage,[pilot])
        record=stage/'execution.json'
        cmd=list(map(str,['bash',base/'recipes/dixtral_asr.sh',stage/'reference.jsonl.gz',stage,'qa']))
        log=stage/'decode.log'
        if not record.is_file():
            env=dict(os.environ,DIXTRAL_PYTHON=str(python),DIXTRAL_AUDIO_LAYER_STAGING='1',
                     HF_HUB_OFFLINE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            with log.open('x') as stream:
                job=subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,env=env,cwd=base)
            write(record,dict(command=cmd,returncode=job.returncode,log_sha256=sha(log)))
            job.check_returncode()
        result=read(record)
        assert result['command']==cmd and result['returncode']==0 and result['log_sha256']==sha(log)
        controls['staged']=sample(stage,python,[pilot])
    canonical=controls['independent']
    assert all(r['cutset_sha256']==canonical['cutset_sha256'] and r['answer_count']==4 for r in controls.values())
    proof=dict(batch_start=pilot,controls=controls,implementation_sha256=sha(base/'recipes/dixtral_stage_audio_blocks.py'),
               identical_native_and_staged_tensors=controls['staged']['tensors']==canonical['tensors'],
               identical_native_and_staged_answers=controls['staged']['prediction_sha256']==canonical['prediction_sha256'],
               independent_native_tensors_match=canonical['tensors']==controls['primary']['tensors'],
               independent_native_answers_match=canonical['prediction_sha256']==controls['primary']['prediction_sha256'],
               native28_control_sha256=sha(inputs/'dixtral-native-staged-token-control.json'))
    old=read(inputs/'dixtral-native-staged-token-control.json')['runs'][-1]
    assert old['placement']=='native-control' and old['inputs_sha256']==canonical['cutset_sha256']
    proof['native28_to_native210_tensors_match']=old['tensors']==canonical['tensors']
    proof['native28_to_native210_answers_match']=old['answers_sha256']==canonical['prediction_sha256']
    destination=inputs/'dixtral-torch210-qa-placement.json'
    if destination.exists():
        assert read(destination)==proof
    else:
        write(destination,proof)
    print({k:v for k,v in proof.items() if type(v) is bool},flush=True)


if __name__=='__main__':
    main()
