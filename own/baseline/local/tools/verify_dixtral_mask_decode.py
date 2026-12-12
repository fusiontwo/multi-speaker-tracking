"""Decode a fixed official sample and compare its transcripts across mask versions."""
import argparse
import ast
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
output=root/'outputs/dixtral-mask-history-control'
metrics=('cp_errors','cp_length','cp_insertions','cp_deletions','cp_substitutions')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


def score(folder):
    tables=list((folder/'decode').rglob('all_session_wer.csv'))
    if not tables:
        return None
    table,=tables
    with table.open() as file:
        row,=csv.DictReader(file)
    case=table.parent/'wer'/row['session_id']
    ref,hyp=case/'ref.json',case/'tcp_wer_hyp.json'
    return dict(score_file_sha256=sha(table),reference_sha256=sha(ref),hypothesis_sha256=sha(hyp),
                errors={k:int(row[k]) for k in metrics},transcripts=read(hyp))

def finished(folder):
    path=folder/'decode.log'
    if not path.is_file():
        return None
    log=path.read_text(errors='replace')
    matches=re.findall(r'^Metrics (\{[^\n]+\})$',log,re.M)
    if not matches:
        return None
    value,=matches
    measured=ast.literal_eval(value)
    scored=score(folder)
    assert scored and all(measured['test_reference_'+k]==v for k,v in scored['errors'].items())
    assert 'All model checkpoint weights were used' in log and 'All the weights of DixtralForConditionalGeneration were initialized' in log
    return dict(seconds=measured['test_reference_runtime'],**scored)


def main(key):
    cpu=key!='ami-sdm'
    if cpu:
        speakers=int(key[-1])
        baseline=root/'outputs'/f'dixtral-asr-lsmix{speakers}-cpu-pilot'
        native_env='dixtral-independent'
        dataset=f'LibriSpeechMix {speakers} speakers'
    else:
        baseline=root/'outputs/dixtral-asr-ami-sdm-primary/group-00000/attempt-001'
        native_env='dixtral-gpu'
        dataset='AMI SDM'
    original=baseline/'reference.jsonl.gz'
    old=score(baseline)
    assert old and (old['errors']['cp_errors'],old['errors']['cp_length'])=={
        'lsmix-2':(1,45),'lsmix-3':(2,52),'ami-sdm':(359,1122)}[key]
    native=read(baseline/'runtime.json')
    assert native['inputs']==sha(original)
    spec=read(base/'evidence/inputs/dixtral-asr-protocol.json')['table_3'][dataset]
    manifest=root/'data/manifests'/spec['manifest']
    assert sha(manifest)==spec['cutset_sha256']
    with gzip.open(original,'rt') as f,gzip.open(manifest,'rt') as all_rows:
        reference,=map(json.loads,f)
        matches=[(i,row) for i,row in enumerate(map(json.loads,all_rows)) if row['id']==reference['id']]
        (position,published),=matches
        assert reference==published
    raw={}
    if cpu:
        lock=read(base/'evidence/inputs/librispeech-test-clean.json')['files']
        for track in reference['tracks']:
            if track['cut']['type']=='PaddingCut':
                continue
            for source in track['cut']['recording']['sources']:
                wav=Path(source['source'])
                relative=str(wav.relative_to(root/'data/libri-verified'))
                assert sha(wav)==lock[relative]
                raw[relative]=lock[relative]
        assert len(raw)==speakers
    else:
        source,=reference['recording']['sources']
        wav=Path(source['source'])
        expected=read(base/'evidence/inputs/dixtral-ami-inputs-full.json')['audio_sha256'][wav.name]
        assert sha(wav)==expected
        raw[str(wav.relative_to(root))]=expected
    roles={}
    for mode in (('asr','asr-mask-history-control') if cpu else ('asr-mask-history-control',)):
        parent=output/(key+('-compact-' if cpu else '-gpu-')+mode)
        parent.mkdir(parents=True,exist_ok=True)
        attempts=sorted(parent.glob('attempt-*'))
        completed=[d for d in attempts if finished(d)]
        if completed:
            work,=completed
        else:
            work=parent/f'attempt-{len(attempts)+1:03d}'
            work.mkdir()
            launch_env=dict(os.environ,DIXTRAL_PYTHON=str(root/'env'/native_env/'bin/python'),
                            OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
            if cpu:
                launch_env.update(CUDA_VISIBLE_DEVICES='',DIXTRAL_CPU_LOAD_BF16_CONTROL='1')
            with (work/'decode.log').open('x') as log:
                subprocess.run(['bash',str(base/'recipes/dixtral_asr.sh'),str(original),str(work),mode],
                    stdout=log,stderr=subprocess.STDOUT,check=True,env=launch_env)
        run=read(work/'runtime.json')
        assert all(run[k]==v for k,v in native.items() if k!='source_modified') and run['source_modified']
        if cpu:
            assert run['cpu_load_control']['checkpoint_bf16_tensors']==1026
        metrics_now=finished(work)
        assert metrics_now is not None
        assert metrics_now['reference_sha256']==old['reference_sha256']
        if mode=='asr':
            assert metrics_now['hypothesis_sha256']==old['hypothesis_sha256'] and metrics_now['errors']==old['errors']
        else:
            assert run['diagnostic_mask_source']['commit']=='874450d02a3f35351755179f3da5e243694221a7'
        roles[mode]=dict(source=str(work.relative_to(root)),runtime_sha256=sha(work/'runtime.json'),
                         log_sha256=sha(work/'decode.log'),**metrics_now)
    current=roles.get('asr',old)
    historical=roles['asr-mask-history-control']
    report=dict(baseline=str(baseline.relative_to(root)),original_shape='one original cut in its native speaker batches',
                reference_input_sha256=sha(original),dataset_sha256=sha(manifest),manifest_index=position,input_audio=raw,
                checkpoint_revision=native['checkpoint'],official_weights=read(base/'evidence/inputs/dixtral-asr-protocol.json')['weights'],
                initial_native=old,runs=roles,identical_transcripts=current['hypothesis_sha256']==historical['hypothesis_sha256'],
                score_change={k:historical['errors'][k]-current['errors'][k] for k in metrics},
                scope=f'{native["device"]} BF16 native raw-audio control, one original Table 3 input. The full split is scored separately.')
    path=base/'evidence/inputs'/f'dixtral-{key}-mask-decoding.json'
    path.write_text(json.dumps(report,indent=2)+'\n')
    print(report['identical_transcripts'],report['score_change'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',choices=('ami-sdm','lsmix-2','lsmix-3'),nargs='?',default='lsmix-2')
    main(parser.parse_args().dataset)
