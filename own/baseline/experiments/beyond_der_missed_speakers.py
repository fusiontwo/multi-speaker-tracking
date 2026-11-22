"""Measure the Table V missed-speaker definition on labeled local recordings."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.intervals import activity_segments, by_speaker
from evaluation.io import digest, read_jsonl
from scripts.serial_experiments import save


RESULTS = Path('results/metrics')
OUT = Path('results/failure_analysis/beyond_der_missed_speakers')
PROFILES = ('baseline', 'hybrid_alpha1', 'hybrid_alpha2', 'eda_baseline')


def speaker_rows(session, prediction, metric):
    uem = session['uem']
    ref = by_speaker(session['utterances'], uem)
    hyp = by_speaker(prediction, uem)
    # Namespaces keep an identical reference/hypothesis label from collapsing.
    activity = {('r', key): ivs for key, ivs in ref.items()}
    activity.update({('h', key): ivs for key, ivs in hyp.items()})
    totals = defaultdict(lambda: dict(speech_s=0., correct_s=0., overlap_s=0.,
                                      solo_correct_s=0., solo_other_id_s=0., solo_silent_s=0.))
    mapping = metric['mapping']
    for start, end, active in activity_segments(activity, uem):
        dt = end - start
        speakers = [key for kind, key in active if kind == 'r']
        outputs = [key for kind, key in active if kind == 'h']
        identities = {mapping.get(key) for key in outputs}
        for speaker in speakers:
            row = totals[speaker]
            correct = speaker in identities
            row['speech_s'] += dt
            row['correct_s'] += dt * correct
            if len(speakers) > 1:
                row['overlap_s'] += dt
            elif correct:
                row['solo_correct_s'] += dt
            elif outputs:
                row['solo_other_id_s'] += dt
            else:
                row['solo_silent_s'] += dt
    if len(totals) != metric['reference_count'] or not np.isclose(
            sum(v['speech_s'] for v in totals.values()), metric['reference_speaker_seconds'], rtol=0, atol=1e-5):
        raise ValueError('Reference cohort or scoring time differs')
    for speaker, row in totals.items():
        solo = row['solo_correct_s'] + row['solo_other_id_s'] + row['solo_silent_s']
        if not np.isclose(solo + row['overlap_s'], row['speech_s'], rtol=0, atol=1e-7):
            raise ValueError('Speaker-time partition mismatch')
        row['recall'] = row['correct_s'] / row['speech_s']
        row['paper_miss'] = row['recall'] < .05
        row['zero_recall'] = row['correct_s'] == 0
        # The article does not give a winner rule for mixed solo frames.
        if not row['paper_miss']:
            fate = 'detected'
        elif solo == 0:
            fate = 'overlap_only'
        elif row['solo_other_id_s'] and row['solo_silent_s']:
            fate = 'mixed_other_and_silent'
        elif row['solo_other_id_s']:
            fate = 'other_id_on_solo_errors'
        elif row['solo_silent_s']:
            fate = 'silent_on_solo_errors'
        else:
            fate = 'all_solo_correct_but_overlap_missed'
        yield dict(speaker=speaker, total_speakers=len(totals), solo_s=solo, fate=fate, **row)


def summarize(frame):
    clusters = frame.groupby('group').paper_miss.agg(['sum','count']).to_numpy()
    if len(clusters) > 1:
        draws = np.random.default_rng(2026).integers(len(clusters), size=(2000, len(clusters)))
        resampled = clusters[draws].sum(axis=1)
        ci = np.quantile(resampled[:, 0] / resampled[:, 1], [.025, .975]).tolist()
    else:
        ci = [None, None]
    misses = frame[frame.paper_miss]
    return dict(recordings=frame.session.nunique(), groups=len(clusters), speaker_recordings=len(frame),
                missed=len(misses), zero_recall=int(frame.zero_recall.sum()),
                miss_rate=len(misses)/len(frame), miss_CI95=ci,
                fates={str(k):int(v) for k,v in misses.fate.value_counts().items()},
                missed_solo_seconds=misses[['solo_correct_s','solo_other_id_s','solo_silent_s']].sum().to_dict())


def main():
    manifest = Path('results/manifests/sessions.jsonl')
    sessions = {(s['dataset'], s['session']):s for s in read_jsonl(manifest)}
    evidence = {str(manifest):digest(manifest)}
    records = []

    def collect(dataset, sid, profile, segments, metric):
        session = sessions[dataset, sid]
        for row in speaker_rows(session, segments, metric):
            records.append(dict(dataset=dataset, session=sid, group=session['leakage_group'],
                                split=session['split'], profile=profile, **row))

    for dataset, count in [('libricss',54),('notsofar',129)]:
        for profile in PROFILES:
            path = RESULTS/'beyond_der_local'/profile/dataset
            receipt = path/'completion.json'
            meta = json.loads(receipt.read_text())
            evidence[str(receipt)] = digest(receipt)
            for name in ('predictions','metrics'):
                if digest(path/(name+'.jsonl')) != meta[name+'_sha256']:
                    raise ValueError('Changed frozen prediction or metric')
            metrics = {r['session']:r for r in read_jsonl(path/'metrics.jsonl')}
            predictions = read_jsonl(path/'predictions.jsonl')
            expected = {sid for (domain,sid),s in sessions.items() if domain==dataset and s['split']=='test'}
            if len(expected)!=count or {r['session'] for r in predictions}!=expected or len(predictions)!=count or set(metrics)!=expected:
                raise ValueError('Different held-out cohort')
            for pred in predictions:
                collect(dataset, pred['session'], profile, pred['segments'], metrics[pred['session']])

    root = RESULTS/'mcorec_development_diarization'
    dev = [sid for (domain,sid),s in sessions.items() if domain=='mcorec' and s['split']=='dev']
    if len(dev)!=25:
        raise ValueError('Different MCoRec development cohort')
    for sid in dev:
        receipt = root/sid/'complete.json'
        meta = json.loads(receipt.read_text())
        evidence[str(receipt)] = digest(receipt)
        pred_file = receipt.parent/'predictions.json'
        if digest(pred_file)!=meta['predictions_sha256']:
            raise ValueError('Changed MCoRec prediction')
        predictions = json.loads(pred_file.read_text())
        for profile in PROFILES:
            collect('mcorec',sid,profile,predictions[profile]['segments'],meta['profiles'][profile])
    frame = pd.DataFrame(records)
    if frame.duplicated(['dataset','session','speaker','profile']).any():
        raise ValueError('Duplicate speaker recording')
    OUT.mkdir(parents=True, exist_ok=True)
    table = OUT/'speakers.csv'
    frame.to_csv(table,index=False)
    collapsed=[]
    for (domain,split), subset in frame[frame.total_speakers.between(5,8)].groupby(['dataset','split']):
        matrix=subset.pivot(index=['group','session','speaker'],columns='profile',values='paper_miss')
        if matrix.isna().any().any() or set(matrix)!=set(PROFILES):
            raise ValueError('Unpaired speaker or model')
        for profile in PROFILES[1:]:
            change=matrix[profile].astype(int)-matrix.baseline.astype(int)
            group=change.groupby(level=0).agg(['sum','count']).to_numpy()
            picks=np.random.default_rng(2026).integers(len(group),size=(2000,len(group)))
            boot=group[picks].sum(axis=1)
            lo,hi=np.quantile(boot[:,0]/boot[:,1],[.025,.975]) if len(group)>1 else (None,None)
            collapsed.append(dict(dataset=domain,split=split,profile=profile,baseline='baseline',parents=len(group),
                speaker_recordings=len(matrix),baseline_missed=int(matrix.baseline.sum()),model_missed=int(matrix[profile].sum()),
                no_longer_below_5pct=int(change.lt(0).sum()),newly_below_5pct=int(change.gt(0).sum()),
                miss_rate_delta=change.mean(),lo95=lo,hi95=hi))
    paired=OUT/'paired_crowded.csv'
    pd.DataFrame(collapsed).to_csv(paired,index=False)
    summary = []
    for (domain,split,profile), subset in frame.groupby(['dataset','split','profile']):
        for label,part in [('all',subset),('5–8',subset[subset.total_speakers.between(5,8)])]:
            if len(part):
                summary.append(dict(dataset=domain,split=split,profile=profile,cohort=label,**summarize(part)))
    save(OUT/'summary.json',dict(summaries=summary,table_sha256=digest(table),paired_sha256=digest(paired),inputs=evidence,
        code_sha256=digest(__file__),paper='docs/papers/beyond_der.pdf',paper_sha256=digest('docs/papers/beyond_der.pdf'),
        scope='Local weights. A speaker-recording has recall below 5% under the frozen whole-session assignment. '
              'Zero recall is reported separately. Own identity has precedence if several outputs are active on solo frames. '
              'Mixed solo fates are retained, since Table V gives no tie rule. Local development is distinct from held-out data. '
              'WOLF and MCoRec test have no speaker-time reference. Cluster bootstrap uses recording parent groups.'))
    print(len(frame), 'speaker-recording-profile rows', flush=True)


if __name__ == '__main__':
    main()
