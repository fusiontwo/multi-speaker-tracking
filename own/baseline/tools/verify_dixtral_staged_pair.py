"""Compare the same authentic four-question batch in both GPU environments, including recorded token tensors."""
import argparse
from pathlib import Path
from dixtral_qa_native import base,root,pilot,read,sha,write,validate,check_evaluation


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
    p.add_argument('--with-native-control',action='store_true')
    inspect(p.parse_args().with_native_control)
