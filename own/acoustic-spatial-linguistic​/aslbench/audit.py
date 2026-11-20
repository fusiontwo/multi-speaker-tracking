"""Audit requested execution grids against actual result artifacts."""
import argparse
import json
from pathlib import Path
from .common import dump,load_manifest,safe_id

def run(args):
    root=Path(args.run).resolve();checks=[]
    def check(name,actual,expected,**extra):
        checks.append(dict(name=name,actual=actual,expected=expected,passed=actual==expected,**extra))
    for split in ['dev','test']:
        rows=load_manifest('libricss',split);expected=0;actual=0
        for r in rows:
            raw=Path(r['audio_files'][0]['path'])
            for wav in raw.parent.joinpath('segments').glob('segment_*.wav'):
                for method in ['raw_mono','css_mono','css_mc_mvdr']:
                    expected+=1;folder=root/f'libricss_official_{split}'/r['id']/wav.stem/method
                    path=folder/'result_v2.json' if (folder/'result_v2.json').exists() else folder/'result.json'
                    if path.exists():
                        data=json.loads(path.read_text());actual+=data.get('ctm_preprocessing')=='punctuation_stripped_v2'
        check('LibriCSS '+split,actual,expected)
    for dataset,split in [('notsofar','dev'),('notsofar','test'),('mcorec','dev')]:
        rows=load_manifest(dataset,split)
        actual=sum((root/f'{dataset}_{split}'/safe_id(r['id'])/'result.json').exists() for r in rows)
        check(f'{dataset} {split}',actual,len(rows))
        if dataset=='notsofar':check('SortFormer '+split,sum((root/f'sortformer_{split}'/safe_id(r['id'])/'result.json').exists() for r in rows),len(rows))
        if dataset=='notsofar':check('Community-1 '+split,sum((root/f'community_{split}'/safe_id(r['id'])/'result.json').exists() for r in rows),len(rows))
    for name,key,expected in [('wolf_identity','trial_id',12950),('clean_identity','trial_id',23125),('target_extraction','id',400),('measured_rir_spatial','id',4000)]:
        path=root/name/'trials.jsonl';records=[json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
        check(name,len({r[key] for r in records}),expected,stored_rows=len(records))
        if name=='target_extraction':
            check('TSE absent enrollment truly absent',sum(r['enrolled_speaker'] not in r['mixture_speakers'] for r in records if not r['target_present']),200)
    check('Temporal NKO sessions',len(list((root/'session_factorial').glob('*/result.json'))),285)
    check('NOTSOFAR official shared ASR scores',len(list((root/'notsofar_official_asr').glob('*/*.json'))),515)
    p=root/'text_correction/protocol.json';protocol=json.loads(p.read_text()) if p.exists() else {}
    check('C1 condition evaluations',len(list((root/'text_correction/C1_metrics').glob('*/*.json'))),protocol.get('meetings',36)*14)
    check('C2 controlled cases',len(list((root/'text_correction/C2').glob('*.json'))),140)
    p=root/'audio_language/protocol.json';protocol=json.loads(p.read_text()) if p.exists() else {}
    conditions=['T0_text_only','oracle_transcript','T1_raw_mono','T2_raw_plus_ASR','T3_beamformed_mono','T4_separated_tracks','misleading_hint']
    cases={p.parent.name for p in (root/'audio_language').glob('*/T1_raw_mono.json')}
    for c in conditions:check('C3 '+c,len(list((root/'audio_language').glob('*/'+c+'.json'))),protocol.get('n_cases',48))
    fusion={p.parent.name for p in (root/'fusion').glob('*/result.json')}
    check('D exact shared case set',sorted(fusion),sorted(cases))
    check('D eight-condition results',sum(len(json.loads(p.read_text())['conditions']) for p in (root/'fusion').glob('*/result.json')),protocol.get('n_cases',48)*8)
    check('RealMAN declared four-room recordings',len(list((root/'realman_localization').glob('*/result.json'))),689)
    check('C2 actual-error context conditions',sum(len(list((root/'real_error_detection').glob('*/'+c+'.json'))) for c in ['none','correct','shuffled','unrelated']),protocol.get('n_cases',48)*4)
    conditions=['isolated_source_0','isolated_source_1','raw_mixture','raw_correct_hint','raw_misleading_hint','text_correct_hint','text_misleading_hint']
    check('Clean-source ALM counterfactuals',sum(len(list((root/'clean_counterfactual').glob('*/'+c+'.json'))) for c in conditions),105)
    passed=all(r['passed'] for r in checks)
    dump(root/'integrity_audit.json',dict(automated_grid_integrity_passed=passed,checks=checks,
        guide_complete=False,note='Grid integrity does not establish completion of physical geometry/moving-room measurements or human audibility validation.'))
    for r in checks:
        if not r['passed']:print(json.dumps(r),flush=True)
    if not passed:raise RuntimeError('Incomplete automated result grid; see integrity_audit.json')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);run(p.parse_args())
