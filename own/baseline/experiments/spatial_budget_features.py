"""Audio-only cached-cluster uncertainty for a supplemental session budget study.

This is not calibrated confidence and never reads reference annotations or
downstream spatial outcomes. No inference setting of the spatial run is changed.
"""
import json,time,datetime,argparse
from pathlib import Path
import numpy as np
import kaldiio
from evaluation.io import digest,write_jsonl

ROOT=Path('results/metrics/estimated_spatial_budget')


def cluster_margin(scores, labels):
    """Mean own-cluster cosine (excluding self) minus strongest other mean."""
    labels=np.asarray(labels);scores=np.asarray(scores)
    assert scores.shape==(len(labels),len(labels)) and np.isfinite(scores).all()
    unique=np.unique(labels);assert len(unique)>1
    means=np.stack([scores[:,labels==c].mean(axis=1) for c in unique],axis=1)
    own=np.empty(len(labels));other=means.copy()
    for j,c in enumerate(unique):
        selected=np.flatnonzero(labels==c);n=len(selected)
        own[selected]=(scores[np.ix_(selected,selected)].sum(axis=1)-scores[selected,selected])/(n-1) if n>1 else 0.
        other[selected,j]=-np.inf
    margins=own-other.max(axis=1)
    return margins


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','run']);a=p.parse_args()
    if a.mode=='prepare':
        ROOT.mkdir(exist_ok=False)
        plan=[]
        for split in ['dev','test']:
            base=Path(f'results/metrics/espnet_libricss_sc_{split}')
            for i,item in enumerate(json.loads((base/'input_plan.json').read_text())):
                source=base/f'{i:03d}'
                plan.append(dict(split=split,index=i,session=item['session'],source=str(source),
                    hashes={f:digest(source/f) for f in ['scores.ark','labels','reco2utt']}))
        (ROOT/'plan.json').write_text(json.dumps(plan,indent=2))
        (ROOT/'protocol.json').write_text(json.dumps(dict(
            created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            source_sha256=digest(__file__),plan_sha256=digest(ROOT/'plan.json'),
            feature='Mean x-vector own-cluster cosine excluding self minus maximum other-cluster mean; singleton own mean0; lowest session mean margin first',
            selection='Whole recordings, one measured spatial action per recording; no GT or spatial outcome used by the heuristic',
            policies=['chronological','random50seeds','low_cluster_margin','oracle_gain','oracle_gain_without_coverage_damage'],
            random_seeds=list(range(2026,2076)),budget_fractions=[k/10 for k in range(11)],
            scheduler_reserve_seconds=.1,
            cost='Offline replay of actually measured per-recording added wall time; common original SC cost separate; complete feature read/compute overhead charged; selection time measured; no ASR needed for activity task',
            oracle='Analysis-only GT gain/damage; integer knapsack with measured future action costs; oracle solver time disclosed separately',
            qualification='Post-hoc session scheduling diagnostic on an already inspected corpus, not utterance candidate detection, channel selection, multi-model scheduling or deployed latency'),indent=2))
        print('Frozen audio-only confidence feature and session-policy definitions.');return
    protocol=json.loads((ROOT/'protocol.json').read_text());assert protocol['source_sha256']==digest(__file__)
    assert protocol['plan_sha256']==digest(ROOT/'plan.json')
    plan=json.loads((ROOT/'plan.json').read_text());rows=[];begin=time.perf_counter()
    for entry in plan:
        start=time.perf_counter();source=Path(entry['source'])
        for f,h in entry['hashes'].items():assert digest(source/f)==h
        keys=(source/'reco2utt').read_text().split()[1:]
        labels=dict(line.split() for line in (source/'labels').read_text().splitlines())
        matrices=list(kaldiio.load_ark(str(source/'scores.ark')));assert len(matrices)==1
        margins=cluster_margin(matrices[0][1],[labels[k] for k in keys])
        rows.append(dict(split=entry['split'],index=entry['index'],session=entry['session'],
            mean_margin=float(margins.mean()),median_margin=float(np.median(margins)),
            negative_margin_fraction=float((margins<0).mean()),embedding_count=len(margins),
            feature_wall_seconds=time.perf_counter()-start,source_hashes=entry['hashes']))
    write_jsonl(ROOT/'features.jsonl',rows)
    (ROOT/'completion.json').write_text(json.dumps(dict(recordings=len(rows),
        total_feature_wall_seconds=time.perf_counter()-begin,protocol_sha256=digest(ROOT/'protocol.json'),
        features_sha256=digest(ROOT/'features.jsonl')),indent=2))
    print(f'Computed uncertainty for {len(rows)} recordings without labels or spatial outcomes.')


if __name__=='__main__':main()
