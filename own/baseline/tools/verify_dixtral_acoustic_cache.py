"""Authenticate native question batches, generation tensors and audio-encoder reuse against a raw control."""
import argparse
from pathlib import Path

from dixtral_qa_native import base, root, read, sha, write, check_evaluation


def verify(mode):
    baseline = root / 'outputs/dixtral-native-qa/group-00000'
    candidate = root / 'outputs' / f'dixtral-audio-cache-{mode}-first4'
    starts = [0, 4, 24, 28]
    control_scope = read(baseline / 'subset.json')
    selected = read(candidate / 'subset.json')
    assert control_scope['batch_starts'][:4] == selected['batch_starts'] == starts
    assert selected['full_cutset_sha256'] == control_scope['full_cutset_sha256']
    assert selected['selected_cutset_sha256'] == sha(candidate/'reference.jsonl.gz')
    for key, row in selected['raw_recordings'].items():
        assert row == control_scope['raw_recordings'][key] and sha(Path(row['path'])) == row['sha256']
    old, new = [read(d/'runtime.json') for d in (baseline, candidate)]
    for k in ('python','code','device','checkpoint','packages','configuration','decoder_placement',
              'wave_or_mask_transform_sha256','placement_implementation_sha256'):
        assert new[k] == old[k], k
    assert new['acoustic_cache'] == mode and new['acoustic_cache_sha256'] == sha(base/'recipes/dixtral_acoustic_cache.py')
    control_file = baseline/'decode/test/qa_results.json'
    assert sha(control_file) == read(baseline/'completed.json')['predictions_sha256']
    assert read(control_file)[:16] == read(candidate/'decode/test/qa_results.json')
    stored, tested = [read(d/'decoder-placement.json') for d in (baseline,candidate)]
    assert len(tested['batches']) == 4 and stored['batches'][:4] == tested['batches']
    trace = read(candidate/'qa-acoustic-cache.json')
    calls = trace['calls']
    assert trace['implementation_sha256'] == new['acoustic_cache_sha256'] and trace['mode'] == mode
    assert [r['cache_hit'] for r in calls] == [False,True,False,True]
    assert all(r['recomputed'] == (mode == 'verify' or not r['cache_hit']) for r in calls)
    if mode == 'verify':
        outputs = [r['raw_output_sha256'] for r in calls]
        assert outputs[0] == outputs[1] and outputs[2] == outputs[3] and outputs[0] != outputs[2]
    report = dict(mode=mode, inputs=selected, checkpoint=new['checkpoint'], raw_control=str(baseline),
                  control_receipt_sha256=sha(baseline/'completed.json'), audio_cache_sha256=new['acoustic_cache_sha256'],
                  outputs_sha256=sha(candidate/'decode/test/qa_results.json'), token_batches=tested['batches'],
                  acoustic_trace_sha256=sha(candidate/'qa-acoustic-cache.json'), calls=calls,
                  evaluation=check_evaluation(candidate/'decode.log',16,4))
    write(base/'evidence/inputs'/f'dixtral-acoustic-cache-{mode}.json',report)
    print(mode, [round(r['seconds'],3) for r in calls], report['evaluation']['elapsed_seconds'], flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['verify','reuse'])
    verify(p.parse_args().mode)
