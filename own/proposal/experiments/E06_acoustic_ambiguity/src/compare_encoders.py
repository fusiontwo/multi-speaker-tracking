"""Compare fixed-identity errors on the exact same targets using paired meeting resampling."""
from study import *

base = out(6) / 'wespeaker'
if not (base / 'receipt.json').exists():
    raise SystemExit(0)
records = []
for f in sorted(base.glob('MTG_*.json')):
    r = json.loads(f.read_text())
    for u in r['records']:
        records.append(dict(meeting_id=r['meeting_id'], utterance_id=u['utterance_id'],
                            wespeaker_prediction=u['prediction'], failure=u['error'], cosine=json.dumps(u['scores'])))
d = aligned().merge(pd.DataFrame(records), on=KEY, how='left', validate='one_to_one')
assert len(d) == len(records) and d.failure.notna().all()
d['WeSpeaker_err'] = d.failure.ne('') | d.wespeaker_prediction.ne(d.speaker)
csv(d[KEY + ['split','duration','speaker','Acoustic','wespeaker_prediction','failure','cosine','Acoustic_err','WeSpeaker_err']],
    out(6) / 'encoder_predictions.csv')
rows = []
for split, g in [('A', d), ('official_test', d[d.split.eq('eval_set')])]:
    short = g.duration.le(.75).to_numpy()
    for name, subset in [('all', np.ones(len(g), bool)), ('short', short), ('remaining', ~short)]:
        t = g[subset]
        row = dict(split=split, group=name, n=len(t), meetings=t.meeting_id.nunique(),
                   native_invalid=t.failure.ne('').sum(), both_wrong=(t.Acoustic_err & t.WeSpeaker_err).sum())
        for tag, val in [('ECAPA', t.Acoustic_err), ('WeSpeaker', t.WeSpeaker_err),
                         ('WeSpeaker_minus_ECAPA', t.WeSpeaker_err.astype(int)-t.Acoustic_err.astype(int))]:
            row[tag], row[tag+'_low'], row[tag+'_high'] = cluster(t, val, np.ones(len(t)))
        rows.append(row)
    # Compute the before/after difference with the same resampled meetings in both denominators.
    keys = sorted(g.meeting_id.unique())
    w = draws(keys)
    for model in ['Acoustic','WeSpeaker']:
        results = []
        for mask in [short, ~short]:
            t = g[mask].groupby('meeting_id')[model+'_err'].agg(['sum','size']).reindex(keys, fill_value=0)
            results.append((100*t['sum'].sum()/t['size'].sum(), ratio(t['sum'], t['size'], w)))
        row = dict(split=split, group=model+' short minus remaining', n=len(g), meetings=len(keys))
        row['short_gap'] = results[0][0]-results[1][0]
        row['short_gap_low'], row['short_gap_high'] = bounds(results[0][1]-results[1][1])
        rows.append(row)
csv(pd.DataFrame(rows), out(6) / 'encoder_replication.csv')
