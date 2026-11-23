"""Select on official split, recording availability and historical exposure only."""
from collections import Counter
import json
import pandas as pd
from common import BASE, CONFIG, MANIFEST, OUT, digest, read, save

if __name__=='__main__':
    previous={r['session'] for r in read(BASE/'results/research_direction/audio_cohort.json') if r['split']=='test'}
    prior_census=set(pd.read_csv(BASE/'results/baseline_reanalysis/recordings.csv').query("dataset=='notsofar'").session)
    rows=[]
    for s in map(json.loads,MANIFEST.open()):
        if s['dataset']!='notsofar' or s['split'] not in ('dev','test'):
            continue
        rec=next(r for r in s['recordings'] if r['recording']==CONFIG['array'])
        assert rec['channels']==7 and rec['sample_rate']==16000
        rows.append(dict(session=s['session'],split=s['split'],room=s['metadata']['Room'],
                         cohort='calibration' if s['split']=='dev' else ('previous18' if s['session'] in previous else 'extension'),
                         files=rec['audio_paths'],frames=rec['frames'],recording=rec['recording']))
    rows.sort(key=lambda r:r['session'])
    assert Counter(r['cohort'] for r in rows)=={'calibration':36,'extension':111,'previous18':18}
    save(OUT/'audio_cohort.json',rows)
    save(OUT/'exposure.json',dict(manifest=digest(MANIFEST),previous18=sorted(previous),
         counts=dict(Counter(r['cohort'] for r in rows)),test_in_older_labeled_census=sum(
             r['session'] in prior_census for r in rows if r['split']=='test'),
         label_use='Selection reads recording metadata, split and prior result coverage. No test outcome selects a session.'))
