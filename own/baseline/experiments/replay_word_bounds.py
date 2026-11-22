"""Identify exact-recovery bounds for every verified utterance without imputing word times."""
import argparse
import json
from pathlib import Path
import pandas as pd
from evaluation.io import digest,read_jsonl,write_jsonl
from evaluation.segment_word_bounds import exact_status
from experiments.replay_matched_actions import MIX,GEOM


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cohort',choices=['first32','whole'],required=True)
    args=p.parse_args()
    root=Path('results/metrics/replay_matched_actions')/args.cohort
    prior=json.loads((root/'summary.json').read_text())
    if digest(root/'instances.jsonl')!=prior['records_sha256']:raise ValueError('Changed registered utterances')
    family={'empirical':MIX,'geometry':GEOM}
    outputs={}
    for name,h in prior['input_receipts'].items():
        if digest(name)!=h:raise ValueError('Changed ASR segment or recording')
        q=json.loads(Path(name).read_text())
        output=next(k for k,v in family.items() if Path(name).parent.parent==v)
        outputs[q['recording'] if 'recording' in q else q['recorded_path'],output]=q
    rows=[]
    for r in read_jsonl(root/'instances.jsonl'):
        for action in prior['registered_actions']:
            streams=outputs[r['recording'],action]['asr']
            raw,after=[exact_status(streams[k]['segments'],r['start_s'],r['end_s'],r['reference']) for k in ('raw',r['slot'])]
            rows.append(dict(recording=r['recording'],session=r['session'],uid=r['uid'],slot=r['slot'],clock_s=r['clock_s'],
                overlap=r['overlap'],action=action,raw_status=raw,after_status=after,
                guaranteed_gain=raw=='impossible' and after=='certain',
                possible_gain=raw!='certain' and after!='impossible',
                guaranteed_damage=raw=='certain' and after=='impossible',
                possible_damage=raw!='impossible' and after!='certain'))
    f=pd.DataFrame(rows);stats=[]
    for (shift,over,action),g in f.groupby(['clock_s','overlap','action']):
        stats.append(dict(clock_s=float(shift),overlap=bool(over),action=action,instances=len(g),
            unique_dialogues=g.session.nunique(),raw_exact_certain=int((g.raw_status=='certain').sum()),
            raw_exact_possible=int((g.raw_status!='impossible').sum()),after_exact_certain=int((g.after_status=='certain').sum()),
            after_exact_possible=int((g.after_status!='impossible').sum()),
            **{k:int(g[k].sum()) for k in ('guaranteed_gain','possible_gain','guaranteed_damage','possible_damage')}))
    out=root/'bounds';out.mkdir(exist_ok=True)
    write_jsonl(out/'utterance_bounds.jsonl',rows)
    pd.DataFrame(stats).to_csv(out/'conditions.csv',index=False)
    result=dict(conditions=stats,protocol_sha256=prior['protocol_sha256'],source_summary_sha256=digest(root/'summary.json'),
        estimator_sha256=digest('evaluation/segment_word_bounds.py'),code_sha256=digest(__file__),
        records_sha256=digest(out/'utterance_bounds.jsonl'),table_sha256=digest(out/'conditions.csv'),
        interpretation='Identification bounds over unobserved word times, conditional on fixed observed ASR segments, reference utterance window and clock. Every interior ASR word must be included, and boundary words preserve their order. Simultaneous upper bounds are conservative because independent boundary assignments can conflict across targets, methods or utterances. No true word-alignment or test-dependent threshold is assumed. These intervals describe ambiguity and are separate from statistical confidence intervals.')
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(pd.DataFrame([v for v in stats if v['clock_s']==.03]).to_string(index=False))


if __name__=='__main__':main()
