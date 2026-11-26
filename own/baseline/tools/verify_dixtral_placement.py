"""Check the publisher's four-question answers across native and staged CUDA inference."""
import json
from pathlib import Path

import yaml
from dixtral_qa_native import base, check_evaluation, pilot, read, root, sha, validate, write


def verify():
    native = root/'outputs/dixtral-native-qa-independent/group-01428'
    trials = [root/'outputs'/f'dixtral-qa-placement-1428-v{i}' for i in (1,2,3)]
    candidate = trials[-1]
    python = root/'env/dixtral-independent/bin/python'
    outcomes = []
    configs = []
    for run in (native, candidate):
        receipt, _ = validate(run, [pilot], python)
        assert receipt['device'] == 'cuda'
        assert all(sha(Path(v['path']))==v['sha256'] for v in read(run/'subset.json')['raw_recordings'].values())
        cfg = yaml.safe_load((run/'hydra/.hydra/config.yaml').read_bytes())
        assert cfg['data']['dev_cutsets']==cfg['data']['eval_cutsets']==[str(run/'reference.jsonl.gz')]
        assert cfg['training']['output_dir']==str(run/'decode')
        for key in ('dev_cutsets','eval_cutsets'):
            cfg['data'][key]=['reference.jsonl.gz']
        cfg['training']['output_dir']='decode'
        configs.append(cfg)
        outcomes.append(dict(folder=str(run),receipt=receipt,evaluation=check_evaluation(run/'decode.log',4,4)))
    assert configs[0]==configs[1]
    assert read(native/'runtime.json')==read(candidate/'runtime.json')
    assert outcomes[0]['receipt']['predictions_sha256']==outcomes[1]['receipt']['predictions_sha256']
    placements=[]
    for run in trials:
        placement=read(run/'decoder-placement.json')
        assert placement['python']==str(python) and placement['allocator_fraction']==0.39
        log=run/'decode.log'
        if run!=candidate:
            error,=[s for s in log.read_text().splitlines() if s.startswith('torch.OutOfMemoryError:')]
            assert not placement['batches'] and not (run/'decode/test/qa_results.json').exists()
            placements.append(dict(folder=str(run),placement=placement,log_sha256=sha(log),error=error,
                                   implementation_sha256=sha(run/'placement-implementation.py')))
        else:
            code=sha(base/'recipes/dixtral_decoder_offload.py')
            assert placement['implementation_sha256']==code and len(placement['batches'])==1
            assert placement['decoder_blocks']==30 and placement['audio_blocks']==32
            placements.append(dict(folder=str(run),placement=placement,log_sha256=sha(log),implementation_sha256=code))
    proof=dict(native_batch=pilot,questions=4,scope='One full native batch. Native generation tokens were not retained in the historical run. The entire scored answer file was compared.',
               outputs=outcomes,placement_attempts=placements)
    write(base/'evidence/inputs/dixtral-staged-qa-pilot.json',proof)
    print(outcomes[0]['receipt']['predictions_sha256'],[v['evaluation']['elapsed_seconds'] for v in outcomes],flush=True)


if __name__=='__main__':
    verify()
