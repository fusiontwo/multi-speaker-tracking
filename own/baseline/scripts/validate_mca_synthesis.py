"""Independently sum every generated mixture and check all waveform hashes."""
from pathlib import Path
import json
import random
import time
import numpy as np
import soundfile as sf
from evaluation.io import digest,read_jsonl
from baselines.mca_dcf_ds.adaptation_data import candidates,sample_pool,read_pool,array_hash,load_scheduler,schedule


def validate():
    begin=time.perf_counter();root=Path('results/metrics/mca_adaptation_synthesis')
    cfg=json.loads(Path('configs/mca_adaptation_synthesis.json').read_text())
    count=0;mixtures=0;samples=0;hashes={};scheduler=load_scheduler()
    for split in ['dev','test']:
        lock=json.loads((root/split/'protocol_lock.json').read_text())
        assert lock['configuration_sha256']==digest('configs/mca_adaptation_synthesis.json')
        assert lock['implementation_sha256']==digest('baselines/mca_dcf_ds/adaptation_data.py')
        assert lock['code_sha256']==digest('experiments/mca_adaptation_synthesis.py')
        assert lock['scheduler_sha256']==digest('vendor/jsalt_original/tools/gen_mixspec_mtg.py')
        hashes[str(root/split/'protocol_lock.json')]=digest(root/split/'protocol_lock.json')
        for i,entry in enumerate(lock['cohort']):
            folder=root/split/f'{i:03d}';s=json.loads((folder/'summary.json').read_text())
            assert s['source_audio_sha256']==digest(entry['audio_path'])
            for name,sha in s['artifact_hashes'].items():assert digest(folder/name)==sha
            for path,sha in s['source_hashes'].items():assert digest(path)==sha
            prior_folder=Path('results/metrics/adaptation_full_cohort')/split/folder.name
            p=np.load(prior_folder/'priors.npz');meta=json.loads((prior_folder/'summary.json').read_text())
            assert s['prior_sha256']==digest(prior_folder/'priors.npz')
            rows=candidates(p['boundaries_samples'],p['clean_activity'],meta['speakers'])
            recorded=read_jsonl(folder/'candidates.jsonl')
            # The sampled entries retain a source-waveform hash in both the
            # complete candidate ledger and the selected-pool ledger.
            assert rows==[{k:v for k,v in r.items() if k!='source_array_sha256'} for r in recorded]
            chosen,shortages=sample_pool(rows,meta['speakers'],10,random.Random(s['seed']))
            actual=read_jsonl(folder/'selected_segments.jsonl')
            assert chosen==[{k:v for k,v in r.items() if k!='source_array_sha256'} for r in actual]
            assert shortages==s['shortages']
            bank=read_pool(entry['audio_path'],chosen,16000,7)
            for row in actual:assert array_hash(bank[row['segment_id']])==row['source_array_sha256']
            for row in recorded:
                if 'source_array_sha256' in row:assert array_hash(bank[row['segment_id']])==row['source_array_sha256']
            recipes=read_jsonl(folder/'recipes.jsonl');measure=read_jsonl(folder/'rendered.jsonl')
            assert len(recipes)==len(measure)==s['mixtures']
            total=0
            for j,(recipe,m) in enumerate(zip(recipes,measure)):
                timing=schedule(chosen,16000,s['seed']+j+1,cfg['target_overlap_ratio'],cfg['silence_probability'],cfg['silence_duration'],scheduler)
                assert timing=={k:v for k,v in recipe.items() if k not in ['seed','mixture_id']}
                assert m['mixture_id']==recipe['mixture_id']==j
                # Independent Eq14 implementation: no call to production render().
                x=np.zeros((recipe['length_samples'],7),dtype=np.float32)
                for e in recipe['events']:
                    src=bank[e['segment_id']];a=e['offset_sample']
                    x[a:a+len(src),:]=x[a:a+len(src),:]+src
                assert len(x)==m['samples'] and array_hash(x)==m['waveform_sha256']
                assert float(abs(x).max())==m['peak_absolute_sample']
                if j==0:
                    saved,sr=sf.read(folder/'first_mixture.wav',dtype='float32',always_2d=True)
                    assert sr==16000 and np.array_equal(saved,x)
                total+=len(x)
            assert total==s['rendered_samples'] and total/16000>=14400
            assert (total-recipes[-1]['length_samples'])/16000<14400
            hashes[str(folder/'summary.json')]=digest(folder/'summary.json')
            count+=1;mixtures+=len(recipes);samples+=total
    kd=json.loads(Path('results/metrics/mca_kd_contract/summary.json').read_text())
    assert kd['teacher_before']==kd['teacher_after'] and kd['student_before']!=kd['student_after']
    assert kd['original_model_state_tensors']==531 and kd['actual_training_examples']==1
    assert not kd['full_adaptation_training']
    for path,sha in kd['source_hashes'].items():assert digest(path)==sha
    hashes['results/metrics/mca_kd_contract/summary.json']=digest('results/metrics/mca_kd_contract/summary.json')
    report=json.loads((root/'summary.json').read_text())
    assert report['mixtures']==mixtures and abs(report['generated_seconds']-samples/16000)<1e-8
    result=dict(status='all_actual_synthesis_waveforms_independently_replayed',recordings=count,
        mixtures=mixtures,rendered_samples_per_channel=samples,generated_seconds=samples/16000,
        validated_source_hashes=hashes,validation_seconds=time.perf_counter()-begin,
        kd_contract_updates=1,full_original_MCA_training_complete=False,
        validator_sha256=digest(__file__))
    Path('results/logs/mca_synthesis_validation.json').write_text(json.dumps(result,indent=2))
    return result


if __name__=='__main__':print(json.dumps(validate(),indent=2))
