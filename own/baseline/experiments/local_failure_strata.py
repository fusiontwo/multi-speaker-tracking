"""Summarize the frozen local census at utterance, speaker and recording level."""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.io import digest
from scripts.serial_experiments import save


ROOT=Path('results/failure_analysis/local_census')
TABLES=Path('results/tables')


def with_intervals(data, indicator):
    counts=data.groupby('group',sort=True)[indicator].agg(['sum','size']).to_numpy()
    positives,total=counts.sum(axis=0)
    bounds=[None,None]
    if len(counts)>1:
        indices=np.random.default_rng(2026).integers(len(counts),size=(2000,len(counts)))
        draws=counts[indices].sum(axis=1)
        bounds=np.quantile(draws[:,0]/draws[:,1],[.025,.975]).tolist()
    return dict(events=int(positives),units=int(total),parents=len(counts),rate=positives/total,ci_low=bounds[0],ci_high=bounds[1])


def main():
    summary=json.loads((ROOT/'summary.json').read_text())
    sessions=pd.read_csv(ROOT/'recordings.csv')
    if summary['recordings_sha256']!=digest(ROOT/'recordings.csv') or len(sessions)!=378:
        raise ValueError('Incomplete census')
    conditions=[]; performance=[]
    for (dataset,split,role),files in sessions.groupby(['dataset','split','role']):
        records=[]
        for row in files.itertuples():
            path=ROOT/dataset/split/row.session/'turns.jsonl.gz'
            if digest(path)!=row.table_sha256:raise ValueError('Turn ledger changed')
            with gzip.open(path,'rt') as stream:
                for line in stream:
                    r=json.loads(line)
                    if r['prediction_status']!='scored':raise ValueError('Unexpected score status')
                    records.append(dict(session=row.session,group=row.group,speaker=r['ground_truth_speaker'],
                        dur=r['scored_duration'],spk_s=r['speaker_total_speaking_duration'],overlap=r['overlap_ratio'],
                        concurrency=r['concurrent_speaker_count'],speakers=r['total_speaker_count'],miss=r['utterance_level_miss'],
                        confusion=r['speaker_confusion'],overlap_miss=r['overlap_induced_miss'],never=r['speaker_level_miss'],
                        low_recall=r['paper_missed_speaker'],first_appearance=r['first_appearance']))
        frame=pd.DataFrame(records)
        if len(frame)!=files.turns.sum():raise ValueError('Turn count mismatch')
        speaker=frame.drop_duplicates(['session','speaker']).copy()
        ids=dict(dataset=dataset,split=split,role=role)
        for data,unit,feature,levels,outcomes in (
            (frame,'utterance','overlap',[-1e-12,0,.25,.5,.75,1.00000001],['miss','confusion','overlap_miss']),
            (frame,'utterance','dur',[0,1,2,5,10,np.inf],['miss','confusion']),
            (frame,'utterance','spk_s',[0,10,30,60,120,np.inf],['miss','confusion']),
            (frame,'utterance','speakers',None,['miss','confusion']),
            (frame,'utterance','concurrency',None,['miss','confusion','overlap_miss']),
            (frame,'utterance','first_appearance',None,['miss','confusion']),
            (speaker,'speaker-recording','spk_s',[0,10,30,60,120,np.inf],['never','low_recall'])):
            strata=pd.cut(data[feature],levels,include_lowest=True,precision=9) if levels else data[feature]
            for name,g in data.groupby(strata,observed=True):
                for indicator in outcomes:
                    conditions.append(dict(**ids,unit=unit,feature=feature,bin=str(name),outcome=indicator,**with_intervals(g,indicator)))
        den=files.reference_speaker_seconds.sum()
        performance.append(dict(**ids,recordings=len(files),parents=files.group.nunique(),turns=len(frame),speaker_recordings=len(speaker),
            DER=files[['miss_seconds','false_alarm_seconds','confusion_seconds']].sum().sum()/den,MI=files.miss_seconds.sum()/den,
            FA=files.false_alarm_seconds.sum()/den,CF=files.confusion_seconds.sum()/den,mean_recording_JER=files.JER.mean(),
            first_stop_MAE=(files.first_stop-files.reference_count).abs().mean(),missed_turns=int(frame.miss.sum()),
            confused_turns=int(frame.confusion.sum()),unseen_speakers=int(speaker.never.sum()),low_recall_speakers=int(speaker.low_recall.sum())))
    a=TABLES/'local_failure_strata.csv';b=TABLES/'local_failure_performance.csv'
    pd.DataFrame(conditions).to_csv(a,index=False);pd.DataFrame(performance).to_csv(b,index=False)
    save(ROOT/'analysis.json',dict(rows=performance,condition_rows=len(conditions),strata_sha256=digest(a),
        performance_sha256=digest(b),census_sha256=digest(ROOT/'summary.json'),source_sha256=digest(__file__),
        CI='2,000 parent/meeting bootstrap draws, seed 2026. No CI for single-parent strata. Multiple outcomes may occur in the same turn; distinct speaker records have equal weight in speaker-level estimates.'))
    print(len(sessions),sum(x['turns'] for x in performance),len(conditions))


if __name__=='__main__':
    main()
