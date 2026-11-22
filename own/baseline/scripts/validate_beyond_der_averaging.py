"""Post-hoc Dev-only checkpoint-averaging diagnostic; frozen Test stays intact."""
import argparse
import gc
import json
from pathlib import Path

import torch

from baselines.beyond_der.run import load_checkpoint
from baselines.beyond_der.train_cached import cache_examples,validate_cached
from evaluation.io import digest,read_jsonl


def main():
    p=argparse.ArgumentParser();p.add_argument('--profiles',nargs='+',default=['baseline','hybrid_alpha1'])
    a=p.parse_args();torch.set_num_threads(4);torch.manual_seed(2026)
    sessions=[s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset'] in ['mcorec','notsofar'] and s['split']=='dev']
    assert len(sessions)==61
    cache=None;result=[]
    for profile in a.profiles:
        folder=Path('checkpoints')/('beyond_der_local_'+profile)
        provenance=json.loads((folder/'provenance.json').read_text())
        for file,expected in provenance['source_sha256'].items():assert digest(file)==expected
        index=json.loads((folder/'validation_index.json').read_text())
        best=min(index,key=lambda r:(r['der'],r['path']))
        rows=[]
        for name,path in [('best_single_dev_checkpoint',Path(best['path'])),('frozen_ten_checkpoint_average',folder/'averaged.pt')]:
            model,frontend,ck=load_checkpoint(path,'cuda')
            if cache is None:
                cache,evidence=cache_examples(sessions,frontend)
            original={(r['dataset'],r['session']):r for r in json.loads((folder/'feature_evidence.json').read_text()) if r['split']=='dev'}
            for row in evidence:
                before=original[row['dataset'],row['session']]
                for key in ['frames','speakers','feature_sha256','labels_sha256','start','end']:
                    assert row[key]==before[key],(profile,row['session'],key)
            der,metrics=validate_cached(model,sessions,cache,frontend,'cuda',2026)
            if name=='best_single_dev_checkpoint':
                assert abs(der-best['der'])<1e-8,(profile,der,best['der'])
            rows.append(dict(kind=name,checkpoint=str(path),checkpoint_sha256=digest(path),development_DER=der,
                development_count_MAE=sum(abs(m['estimated_count']-m['reference_count']) for m in metrics)/len(metrics)))
            del model,ck;gc.collect();torch.cuda.empty_cache()
        result.append(dict(profile=profile,dev_sessions=61,checkpoints=rows,
            averaged_minus_best_dev_DER=rows[1]['development_DER']-rows[0]['development_DER'],
            original_validation_reproduced=True,all_original_dev_features_bitwise_verified=True))
    output=Path('results/metrics/beyond_der_local')/('averaging_diagnostic_'+'_'.join(a.profiles)+'.json')
    output.write_text(json.dumps(dict(status='completed_posthoc_development_diagnostic',profiles=result,
        test_predictions_changed=False,test_data_loaded=False,checkpoint_policy_changed=False,
        purpose='Investigate local training/averaging behavior, not tune held-out performance or replace the frozen averaged result',
        original_pretraining_absent=True,generator_sha256=digest(__file__)),indent=2)+'\n')
    print(output.read_text(),flush=True)


if __name__=='__main__':main()
