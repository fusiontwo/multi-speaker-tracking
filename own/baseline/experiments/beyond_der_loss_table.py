"""Compare the four local TA loss conditions on identical recordings with NIST checks."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest, read_jsonl
from experiments.beyond_der_local_nist import ROOT, verify_recordings
from scripts.serial_experiments import save


BASE = Path('results/metrics/beyond_der_local_loss_comparison')
PLAN = Path('configs/beyond_der_local_loss_comparison.json')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('profile', choices=['gated_duration','hybrid_duration'])
    profile = parser.parse_args().profile
    output = BASE/profile/'scores'
    checks = verify_recordings([profile], output/'nist', PLAN)
    if checks['conditions'] != 183:
        raise ValueError('Incomplete independent scoring')
    metrics = []
    receipts = {}
    scores = []
    for domain, size in [('libricss',54),('notsofar',129)]:
        for variant in ('baseline','hybrid_alpha1',profile):
            folder = ROOT/variant/domain
            meta = json.loads((folder/'completion.json').read_text())
            path = folder/'metrics.jsonl'
            if digest(path) != meta['metrics_sha256']:
                raise ValueError('Metric hash mismatch')
            receipts[str(path)] = digest(path)
            frame = pd.DataFrame(read_jsonl(path))
            if len(frame) != size or frame.session.nunique() != size:
                raise ValueError('Cohort size mismatch')
            frame['profile'] = variant
            metrics.append(frame)
        local = pd.concat(metrics[-3:])
        if not local.groupby('session').reference_count.nunique().eq(1).all() or local.session.nunique()!=size:
            raise ValueError('Methods scored against different reference rosters')
        for name, group in local.groupby('profile'):
            for label, part in [('all',group),('5-8',group[group.reference_count.between(5,8)])]:
                if part.empty:
                    continue
                counts = part.estimated_count - part.reference_count
                time_columns = ['miss_seconds','false_alarm_seconds','confusion_seconds']
                der = part[time_columns].sum().sum()/part.reference_speaker_seconds.sum()
                scores.append(dict(dataset=domain,profile=name,cohort=label,meetings=part.session.nunique(),
                    parents=part.leakage_group.nunique(),DER=der,recording_mean_JER=part.JER.mean(),
                    exact_count=counts.eq(0).mean(),within_one=counts.abs().le(1).mean(),
                    count_bias=counts.mean(),count_MAE=counts.abs().mean()))
    individual=pd.concat(metrics)
    table=output/'per_recording.csv'
    individual[['dataset','session','leakage_group','profile','estimated_count','reference_count',
                'reference_speaker_seconds','miss_seconds','false_alarm_seconds','confusion_seconds','DER','JER']].to_csv(table,index=False)
    comparison=output/'scores.csv'
    pd.DataFrame(scores).to_csv(comparison,index=False)
    paired=[]
    for domain, frame in individual.groupby('dataset'):
        for label, part in [('all',frame),('5-8',frame[frame.reference_count.between(5,8)])]:
            values=part.assign(hit=part.estimated_count.eq(part.reference_count).astype(int)).pivot(
                index=['leakage_group','session'],columns='profile',values='hit')
            for comparator in ('baseline','hybrid_alpha1'):
                diff=values[profile]-values[comparator]
                groups=diff.groupby(level=0).agg(['sum','count']).to_numpy()
                picks=np.random.default_rng(2026).integers(len(groups),size=(2000,len(groups)))
                sampled=groups[picks].sum(axis=1)
                ci=np.quantile(sampled[:,0]/sampled[:,1],[.025,.975]).tolist() if len(groups)>1 else None
                paired.append(dict(dataset=domain,cohort=label,relative_to=comparator,recordings=len(diff),
                    exact_count_delta=diff.mean(),exact_count_gain=int(diff.gt(0).sum()),
                    exact_count_damage=int(diff.lt(0).sum()),cluster_bootstrap_CI95=ci))
    save(output/'summary.json',dict(profile=profile,rows=scores,paired=paired,inputs=receipts,
        table_sha256=digest(table),score_table_sha256=digest(comparison),nist_sha256=digest(output/'nist/summary.json'),
        code_sha256=digest(__file__),scope='Local Table III objective comparison, recording-weighted count accuracy '
        'and JER, speaker-time-pooled DER, no-collar overlapping speech. The test cohorts were previously exposed.'))


if __name__=='__main__':
    main()
