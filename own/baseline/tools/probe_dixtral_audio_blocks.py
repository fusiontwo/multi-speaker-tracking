"""Run a four-question native control before applying audio-only staging to the first memory-bound batch."""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess

from dixtral_qa_native import base, certified_staging, check_evaluation, prepare_batches, read, root, sha, validate, write


def probe(index):
    python=root/'env/dixtral-independent/bin/python'
    inputs=base/'evidence/inputs'
    control=read(inputs/'dixtral-native-staged-token-control.json')
    control_sha=certified_staging()
    if index==608:
        previous=read(inputs/'dixtral-audio-blocks-1428.json')
        assert previous['identical_tokens'] and previous['identical_labels'] and previous['identical_answers']
        proof=read(inputs/'dixtral-resident-capacity-604.json')
        assert {r['first_unfinished_batch'] for r in proof['runs'].values()}=={608}
    folder=root/'outputs'/f'dixtral-audio-blocks-{index}'
    folder.mkdir(exist_ok=True)
    with (folder/'.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        prepare_batches(folder,[index])
        command=['bash',str(base/'recipes/dixtral_asr.sh'),str(folder/'reference.jsonl.gz'),str(folder),'qa']
        log=folder/'decode.log'
        execution=folder/'execution.json'
        if not execution.exists():
            if log.exists():
                raise RuntimeError(f'Unfinished probe in {folder}')
            env=dict(os.environ,DIXTRAL_PYTHON=str(python),DIXTRAL_AUDIO_LAYER_STAGING='1',
                     OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',HF_HUB_OFFLINE='1')
            with (root/'large-gpu.lock').open('a') as gpu:
                fcntl.flock(gpu,fcntl.LOCK_EX)
                with log.open('x') as stream:
                    proc=subprocess.run(command,env=env,cwd=base,stdout=stream,stderr=subprocess.STDOUT)
            write(execution,dict(command=command,returncode=proc.returncode,log_sha256=sha(log)))
            proc.check_returncode()
        result=read(execution)
        assert result['returncode']==0 and result['command']==command and result['log_sha256']==sha(log)
        validation,_=validate(folder,[index],python)
        native=check_evaluation(log,4,4)
        placement=read(folder/'audio-block-placement.json')
        runtime=read(folder/'runtime.json')
        assert placement['environment']==str(python) and len(placement['batches'])==1
        assert placement['encoder_blocks']==32 and placement['decoder_blocks_staged']==0
        assert placement['implementation_sha256']==runtime['audio_block_placement_sha256']==sha(base/'recipes/dixtral_stage_audio_blocks.py')
        actual=placement['batches'][0]
        assert actual['audio_calls']>0 and actual['tokens']['shape'][0]==actual['labels']['shape'][0]==4
        evidence=dict(native_batch=index,placement_sha256=sha(folder/'audio-block-placement.json'),
                      implementation_sha256=placement['implementation_sha256'],control_sha256=control_sha,
                      validation=validation,native=native,execution_sha256=sha(execution),placement=placement)
        if index==1428:
            target=control['runs'][-1]
            assert target['placement']=='native-control' and validation['predictions_sha256']==target['answers_sha256']
            assert sha(folder/'reference.jsonl.gz')==target['inputs_sha256']
            for key in ('tokens','labels'):
                assert actual[key]==target['tensors'][key]
            evidence.update(identical_answers=True,identical_tokens=True,identical_labels=True)
        else:
            evidence['resident_failures_sha256']=sha(inputs/'dixtral-resident-capacity-604.json')
            for role in ('dixtral-native-qa','dixtral-native-qa-independent'):
                full=root/'outputs'/role/'group-00604'
                receipt=read(full/'completed.json')
                starts=receipt['batch_starts']
                i=starts.index(index)
                canonical=read(full/'decoder-placement.json')
                assert canonical['python']==receipt['environment'] and len(canonical['batches'])==len(starts)
                tensors=canonical['batches'][i]
                assert all(actual[k]==tensors[k] for k in ('tokens','labels'))
                predictions=full/'decode/test/qa_results.json'
                assert sha(predictions)==receipt['predictions_sha256']
                assert read(predictions)[4*i:4*i+4]==read(folder/'decode/test/qa_results.json')
                evidence.setdefault('canonical_comparisons',{})[role]=dict(
                    completed_sha256=sha(full/'completed.json'),placement_sha256=sha(full/'decoder-placement.json'),
                    batch=index,tensors=tensors)
            evidence.update(identical_answers=True,identical_tokens=True,identical_labels=True)
        write(inputs/f'dixtral-audio-blocks-{index}.json',evidence)
        print(index,native['elapsed_seconds'],placement['peak_allocated_bytes'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('index',type=int,choices=(1428,608))
    probe(parser.parse_args().index)
