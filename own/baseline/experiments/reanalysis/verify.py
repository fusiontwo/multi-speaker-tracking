"""Validate the final analysis ledger and optionally seal the reproducible outputs."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import numpy as np
import pandas as pd
from PIL import Image

from evaluation.io import digest
from experiments.reanalysis.census import OUT,read

RECEIPT=OUT/'receipt.json'


def inputs():
    paths=[Path('README.md'),Path('baselines/mca_dcf_ds/infer_four_stream.py'),Path('baselines/mca_dcf_ds/initial_clustering.py'),
           Path('experiments/independent_patse_audit.py'),*Path('experiments/reanalysis').glob('*.py')]
    # Large PCM test fixtures are native regenerable files. Do not require git-ignored scratch waveforms for report verification.
    paths.extend(p for p in OUT.rglob('*') if p.is_file() and p!=RECEIPT and p.suffix not in ('.wav','.pyc')
                 and '__pycache__' not in p.parts and not p.is_symlink())
    return {str(p):digest(p) for p in sorted(set(paths))}


def check():
    u=pd.read_csv(OUT/'utterances.csv.gz')
    assert len(u)==90922 and not u.duplicated(['dataset','session','recording','utterance_id']).any()
    assert len(pd.read_csv(OUT/'recordings.csv'))==378 and len(pd.read_csv(OUT/'speakers.csv'))==2101
    inventory=read(OUT/'dataset_inventory.json')
    assert sum(s['sessions'] for s in inventory)==459
    weights=pd.read_csv(OUT/'weights.csv')
    assert len(weights)==weights.model.nunique()==6
    assert len(pd.read_csv(OUT/'equation_code.csv'))==90
    f=pd.read_csv(OUT/'matched_turns.csv.gz')
    part=pd.read_csv(OUT/'unassigned_insertions.csv')
    cost=pd.read_csv(OUT/'matched_cost.csv')
    assert len(f)==97*5 and len(cost)==36*5 and set(cost.groupby('case').size())=={5}
    assert set(f.groupby(['case','utterance_id']).size())=={5}
    err=pd.concat([f,part],ignore_index=True).groupby(['case','action']).edits.sum().sort_index()
    ref=cost.set_index(['case','action']).errors.sort_index()
    np.testing.assert_array_equal(err,ref)
    a=pd.read_csv(OUT/'libricss_asr.csv.gz')
    assert a.action.value_counts().eq(4479).all() and a.groupby('action').words.sum().eq(96585).all()
    z=pd.read_csv(OUT/'paired_activity_turns.csv.gz')
    assert len(z)==5628 and z.groupby('dataset').session.nunique().eq(18).all()
    speed=pd.read_csv(OUT/'all_action_policies.csv.gz')
    assert (speed.charged_additional_seconds<=speed.budget_seconds+1.e-6).all()
    for _,v in speed[speed.oracle].groupby(['dataset','fraction']):
        assert v[v.policy.eq('oracle dynamic')].recovered_activity.iat[0]>=v.recovered_activity.max()
    assert pd.read_csv(OUT/'mca_fixed_identity.csv').id_confirmed_lexical_recovery.sum()==18
    assert len(pd.read_csv(OUT/'spatial_stability_pairs.csv.gz'))==383*21
    assert len(pd.read_csv(OUT/'acoustics/paired.csv'))==91
    assert len(pd.read_csv(OUT/'bearing_sweep.csv'))==48
    assert len(read(OUT/'validation/patse.json')['rooms'])==36
    assert read(OUT/'validation/patse_missing_cache.json')['previous_synthetic_targets']==0
    assert len(read(OUT/'cleanup.json')['removed_files'])==23 and len(read(OUT/'cleanup.json')['recoverable_outputs'])==90
    for action in ['raw','channel1','spatialnet','mca','arraydps']:
        assert read(OUT/'latency'/(action+'.json'))['transcript_equal']
    dirs=OUT/'figures'
    for pdf in sorted(dirs.glob('*.pdf')):
        assert pdf.with_suffix('.caption.txt').read_text().strip()
        assert pdf.with_suffix('.csv').stat().st_size>0 and '<svg' in pdf.with_suffix('.svg').read_text()[:1500]
        with Image.open(pdf.with_suffix('.png')) as img:
            assert min(img.info['dpi'])>=300
    assert len(list(dirs.glob('*.pdf')))==14
    for md in OUT.glob('*.md'):
        s=md.read_text()
        for link in re.findall(r'\]\(([^)]+)\)',s):
            assert link.startswith('https://') or (md.parent/link).exists() or md.parent/link==RECEIPT,(md,link)
    report=(OUT/'research_observation_report.md').read_text()
    assert len(re.findall(r'^## \d+\.',report,re.M))==12
    for name in ('evaluation_report','research_observation_report'):
        page=subprocess.check_output(['pdftotext',str(OUT/(name+'.pdf')),'-'],text=True)
        assert '화자' in page and 'SpatialNet' in page and 'ArrayDPS' in page
    return dict(sessions=459,labeled_recordings=378,reference_turns=len(u),models=len(weights),matched_crops=36,
                matched_reference_turns=97,whole_recording_paired_turns=len(z),figures=14)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--seal',action='store_true')
    args=parser.parse_args()
    counts=check()
    record=dict(audit_commit='41b77abb9cb19f96ec5d93c1275f2a8577fd23e2',
                archive_commit='9d803d44c534b2d59d8f3b43b0401f4c46743f5f',counts=counts,files=inputs())
    if args.seal and not RECEIPT.exists():
        RECEIPT.write_text(json.dumps(record,indent=2)+'\n')
    assert read(RECEIPT)==record
    print(json.dumps(dict(**counts,verified_files=len(record['files']))))


if __name__=='__main__':
    main()
