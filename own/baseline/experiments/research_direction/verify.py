"""Check the reporting cohort against source timestamps and compare with a fresh scratch replay."""
import argparse
from collections import Counter
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
from PIL import Image
from .common import OLD, OUT, digest, plan, read, save, sessions


def validate(replay):
    other=Path(replay)
    assert other.resolve()!=OUT.resolve()
    canonical=read(OUT/'audio_cohort.json')
    assert len(canonical)==22 and len({r['session'] for r in canonical})==22
    assert not ({'utterances','references','metadata','uem','ground_truth'} & set().union(*(set(r) for r in canonical)))
    # No timers are present in these prediction or score tables.
    bytefiles=['dev_candidates.csv.gz','calibration.json','blind_decisions.csv.gz','scored_blocks.csv.gz','pilot_summary.json',
               'new_tracks.csv','return_events.csv','birth_events.csv','detection_actions.csv','residual_blind.csv.gz',
               'residual_by_session.csv','speaker_budget.csv','matched_alerts.csv','provenance.json']
    identical={}
    for name in bytefiles:
        h=digest(OUT/name);assert h==digest(other/name),name
        identical[name]=h
    for sid,_,path in plan()[:4]:
        assert digest(path)==digest(other/'activity'/(sid+'.json'))
    for fname,drop in [('residual_summary.json','seconds'),('blind_decision_receipt.json','seconds')]:
        a,b=read(OUT/fname),read(other/fname)
        a.pop(drop);b.pop(drop)
        assert a==b
    a,b=[pd.read_csv(q/'budget.csv',keep_default_na=False) for q in [OUT,other]]
    pd.testing.assert_frame_equal(a.drop(columns='cost'),b.drop(columns='cost'),check_exact=True)
    assert (a.cost<=a.cap).all() and (b.cost<=b.cap).all()
    cfg=read(OUT/'pilot_summary.json')
    raw=pd.read_csv(OUT/'blind_decisions.csv.gz',keep_default_na=False,dtype={'base':str})
    score=pd.read_csv(OUT/'scored_blocks.csv.gz',keep_default_na=False)
    source=sessions();reference_bins=Counter()
    for sid,_,path in plan()[4:]:
        v=raw[raw.session==sid];sec=v.block.to_numpy()+.5
        norm=score[score.session==sid].set_index('block')
        assert set(norm.index)==set(v.block)
        activity=np.stack([np.logical_or.reduce([(sec>=s['start'])&(sec<s['end']) for s in turns])
                           for turns in pd.DataFrame(source[sid]['utterances']).groupby('speaker').apply(
                               lambda t:t.to_dict('records'),include_groups=False)])
        actual=activity.sum(0)
        assert np.array_equal(actual,norm.ref_k)
        predicted=np.array([len(k.split('|')) if k else 0 for k in v.base])
        assert np.array_equal(predicted,norm.base_k)
        shortage=actual>predicted
        reference_bins['under']+=int(shortage.sum());reference_bins['total']+=len(sec)
        reference_bins['alarm_hits']+=int((shortage&v.proposal.ne('').to_numpy()).sum())
        reference_bins['added']+=int(v.emit.ne('').sum())
    main=cfg['activity'][0]
    assert (reference_bins['under'],reference_bins['total'],reference_bins['alarm_hits'],reference_bins['added'])==(
        main['missing_count'],main['one'],main['detected'],main['gain']+main['damage'])
    # Recompute lexical utility from original case/turn ledgers for every recorded schedule.
    cost=pd.read_csv(OLD/'matched_cost.csv').query("dataset=='notsofar'").copy()
    receipts=pd.read_csv(OLD/'mca_charged_cost.csv').set_index('case')
    mc=cost.action.eq('mca')
    cost.loc[mc,'seconds']=cost[mc].case.map(receipts.warm_component_seconds)
    cost=cost.set_index(['case','action'])
    probe=pd.read_csv(OUT/'budget_inputs.csv').set_index('session')
    for z in a.itertuples():
        pairs=[s.split('/') for s in z.selected.split()]
        assert len({s for s,_ in pairs})==len(pairs)
        values=[cost.loc[(probe.loc[s,'case'],arm)] for s,arm in pairs]
        assert z.net==sum(v.gain-v.damage for v in values)
        secs=sum(v.seconds for v in values)+(probe.probe_s.sum() if z.policy=='input rank' else 0.)
        assert abs(z.cost-secs)<1e-6
    titles={}
    for p in sorted((OUT/'figures').glob('*.png')):
        with Image.open(p) as im:
            assert min(im.info['dpi'])>=599 and im.width>=3000
            titles[p.stem]=list(im.size)
        ET.parse(p.with_suffix('.svg'))
        assert p.with_suffix('.pdf').read_bytes().startswith(b'%PDF') and p.with_suffix('.txt').stat().st_size>100
    assert len(titles)==4
    dest=OUT/'validation.json'
    for p in OUT.glob('*.md'):
        for address in re.findall(r'\[[^\]]*\]\(([^\s)]+)\)',p.read_text()):
            if '://' not in address and not address.startswith('#') and (p.parent/address)!=dest:
                assert (p.parent/address.split('#')[0]).exists(),(p,address)
    save(dest,dict(passed=True,equal_byte_artifacts=identical,equal_dev_activity=4,
                   measured_budget_max_abs_seconds=float(abs(a.cost-b.cost).max()),
                   scores_and_actions_identical=True,independent_reference_recount=dict(reference_bins),
                   checked_budget_schedules=len(a),figures_600dpi=titles,registered_models=len(read(OUT/'provenance.json')['checkpoints']),
                   scope='Fresh raw feature + four dev NSD runs. Prior test NSD and archived separation/ASR outputs are reused in both executions. Runtime is measured anew.'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--replay',required=True,type=Path);validate(p.parse_args().replay)
