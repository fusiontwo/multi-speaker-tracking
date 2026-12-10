"""Quantify Table 2 posterior variability on a fixed prefix with five draws in each independent raw run."""
import json
from pathlib import Path
import statistics
import sys

from verify_arraydps_table2_draws import base, root, sha, read, verified


def main():
    observations=[]
    estimate_hashes=set()
    ckpt=sha(root/'models/arraydps/model_ckpt.pt')
    assert ckpt==read(base/'locks/direct.json')['arraydps/model_ckpt.pt']['sha256']
    for index in range(10):
        stem=f'{index:04d}'
        folder=root/'data/arraydps/merl-2mix-test'/stem
        manifest=folder/'manifest.json'
        raw=read(manifest)
        assert all(sha(folder/r['file'])==r['sha256'] for r in raw['files'].values())
        obs=dict(index=index,mixture=raw['id'],manifest_sha256=sha(manifest),roles={})
        for role,env,scorefolder,seed_base in [('primary','arraydps-gpu','arraydps-table2-scores',200_400_000),
                       ('independent','arraydps-independent','arraydps-table2-independent-scores',1_200_400_000)]:
            run=root/'outputs'/('arraydps-table2-'+role)
            config=read(run/'protocol.json')
            assert config['executable']==str(root/'env'/env/'bin/python')
            assert config['table']==2 and config['trials']==5 and config['mixtures']==3000 and config['checkpoint_sha256']==ckpt
            score=root/'outputs'/scorefolder/(stem+'.json')
            scored=read(score)
            assert (scored['id'],scored['input_manifest_sha256'])==(raw['id'],sha(manifest)) and len(scored['trials'])==5
            draws=[]
            for k,entry in enumerate(scored['trials']):
                dest=run/stem/f'trial{k}'
                seed=seed_base+index*5+k
                verified(dest,raw,4,seed)
                record=read(dest/'recordings.json')
                assert record['steps']==400 and record['device']=='cuda' and record['executable']==config['executable']
                assert entry['trial_receipt_sha256']==sha(dest/'recordings.json') and record['reconstruction_snr']==entry['reconstruction_snr']
                assert record['estimates_sha256'] not in estimate_hashes
                estimate_hashes.add(record['estimates_sha256'])
                draws.append(dict(seed=seed,metrics=entry['metrics'],reconstruction_snr=entry['reconstruction_snr'],
                                  estimate_sha256=record['estimates_sha256'],receipt_sha256=entry['trial_receipt_sha256'],
                                  inference_seconds=record['inference_seconds']))
            ml=max(range(5),key=lambda k:draws[k]['reconstruction_snr'])
            oracle=max(range(5),key=lambda k:draws[k]['metrics']['SI_SDR_dB'])
            obs['roles'][role]=dict(official_selection=ml,diagnostic_best_reference_SI_SDR=oracle,draws=draws,
                                    scores_sha256=sha(score),run_protocol_sha256=sha(run/'protocol.json'))
        observations.append(obs)
    averages={}
    for role in ('primary','independent'):
        parts=[v['roles'][role] for v in observations]
        winners=[r['draws'][r['official_selection']]['metrics'] for r in parts]
        averages[role]=dict(selected_metrics={k:statistics.mean(w[k] for w in winners) for k in winners[0]},
                            mean_within_mixture_draw_SD_SI_SDR=statistics.mean(statistics.stdev(d['metrics']['SI_SDR_dB'] for d in r['draws']) for r in parts),
                            mean_SI_SDR_gap_to_oracle_selection=statistics.mean(r['draws'][r['diagnostic_best_reference_SI_SDR']]['metrics']['SI_SDR_dB']-w['SI_SDR_dB'] for r,w in zip(parts,winners)),
                            seconds_for_50_draws=sum(d['inference_seconds'] for r in parts for d in r['draws']))
    pairs=[]
    for obs in observations:
        selected=[r['draws'][r['official_selection']]['metrics']['SI_SDR_dB'] for r in obs['roles'].values()]
        pairs.append(selected[1]-selected[0])
    out=dict(scope='First 10/3000 in release order, 100 actual posterior draws. Descriptive sample only.',
             checkpoint_sha256=ckpt,roles=averages,paired_independent_minus_first_SI_SDR=dict(mean=statistics.mean(pairs),
             mean_absolute=statistics.mean(abs(v) for v in pairs),minimum=min(pairs),maximum=max(pairs)),observations=observations)
    dest=base/'evidence/inputs/arraydps-table2-paired-first10.json'
    temp=dest.with_suffix('.pending')
    temp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    temp.replace(dest)
    print(averages,out['paired_independent_minus_first_SI_SDR'],flush=True)


if __name__=='__main__':
    main()
