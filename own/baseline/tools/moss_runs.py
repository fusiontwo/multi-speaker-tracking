"""Verify the recording roster, decode provenance and both text scoring paths for Table 2."""
import hashlib
import json
from pathlib import Path

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
output=root/'outputs'
metrics=('cer_no_spk','cp_cer','delta_cer')
targets={'aishell':(14.84,15.83,.99),'alimeeting':(24.86,22.17,-2.69),'google':(5.97,7.37,1.40),'movies':(6.36,12.76,6.40)}
totals={'aishell':20,'alimeeting':20,'google':25,'movies':800}

def read_run(folder,dataset,environment,mean=False,untimed=False):
    score=folder/('score-untimed.json' if untimed else 'score.json')
    if not score.is_file():return None
    report=json.loads(score.read_text())
    metadata=root/'data/alimeeting/moss-far-mean.jsonl' if dataset=='alimeeting' else root/'data'/('moss-'+dataset)/'validation/metadata.jsonl'
    if untimed:
        assert dataset=='movies'
        metadata=root/'data/moss-movies-original/validation/metadata.jsonl'
    expected={r['file_name'] for line in metadata.read_text().splitlines() if (r:=json.loads(line))}
    assert len(expected)==report['metrics']['count']==totals[dataset]
    assert set(s['sample_id'] for s in report['samples'])==expected
    assert report['metadata_sha256']==hashlib.sha256(metadata.read_bytes()).hexdigest()
    assert len(report['inputs'])==len(report['appendix']['samples'])==len(expected)
    assert {s['sample'] for s in report['inputs']}=={s['sample'] for s in report['appendix']['samples']}==expected
    prompt='movies' if dataset=='movies' else 'timestamps'
    prompt_text=json.loads((base/'locks/moss-paper-prompts.json').read_text())['prompts'][prompt]
    revision=json.loads((base/'locks/hub.json').read_text())['moss']['revision']
    originals={}
    if dataset=='aishell' and not mean:
        proof=json.loads((base/'evidence/inputs/moss-aishell-eight-channel-reader.json').read_text())
        originals={r['published_mono']:r for r in proof['rows']}
        assert len(originals)==totals['aishell']
    for item in report['inputs']:
        result=folder/item['prediction']
        raw=result.read_bytes()
        assert hashlib.sha256(raw).hexdigest()==item['prediction_sha256']
        record=json.loads(raw)
        assert item['runtime']==record.get('runtime') and item['generation']==record.get('generation')
        if originals:
            r=originals[Path(item['sample']).name]
            waveform=dict(frames=r['frames'],f32le_sha256=r['arithmetic_mean_f32le_sha256'])
            assert item['observed_waveform']==record['observed_waveform']==waveform
            assert item['audio_sha256']==r['raw_sha256'] and r['raw_reader_equals_arithmetic_mean']
            assert record['runtime'] and record['generation']['max_new_tokens']==65536
        if item['runtime']:
            assert item['runtime']['python']==str(root/'env'/environment/'bin/python') and item['runtime']['checkpoint']==revision
            assert record['input_sha256']==item['audio_sha256']
            if not mean:
                assert record['file_name']==item['sample']
            g=item['generation']
            assert g['prompt']==prompt and g['prompt_sha256']==hashlib.sha256(prompt_text.encode()).hexdigest() and not g['do_sample']
        else:
            assert mean and environment=='moss'
            assert str(root/'env/moss/lib') in result.with_suffix('.log').read_text()
    eligible=sum(s['cp_valid'] and s['cer_chars']>0 for s in report['appendix']['samples'])==len(expected)
    return dict(values=[report['appendix'][k] for k in metrics],collaborator=[report['metrics_percent'][k] for k in metrics],all_valid=eligible)

def matches(run,dataset):
    return run is not None and run['all_valid'] and all(v is not None and abs(v-t)<=.10 for v,t in zip(run['values'],targets[dataset],strict=True))
