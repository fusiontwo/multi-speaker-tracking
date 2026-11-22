"""Reconcile matched RTTM crops and organizer edits across the pre-registered cohorts."""
import csv
import os
from pathlib import Path

import numpy as np

from evaluation.io import digest, read_jsonl
from experiments.mca_frozen_evaluation import LOCK, MODEL, read
from experiments.mca_paper_cohort import OUT, PLAN
from scripts.serial_experiments import save

TABLE = Path('results/tables/paper_mca_meetings.csv')


def meeting(sid,role):
    root=MODEL/sid
    folder=root/'rttm_asr'
    scored=read(folder/'summary.json')
    audit=read(folder/'error_audit.json')
    plan=read(folder/'protocol.json')
    if (plan['session']!=sid or scored['run']!=digest(folder/'protocol.json') or audit['scoring']!=digest(folder/'summary.json')
            or plan['rttm']!=audit['inputs']['estimated_rttm'] or digest(folder/'estimated.rttm')!=plan['rttm']
            or plan['inference_receipt']!=digest(root/'complete.json')):
        raise ValueError(f'Changed scored artifact for {sid}')
    inference=read(root/'protocol.json')
    if inference['model']!=read(LOCK)['file_sha256'][str(MODEL/'selected.pt')]:
        raise ValueError('Wrong model')
    missing=audit['reference_words_without_mapped_enrollment']
    result=dict(session=sid,role=role,release_split=audit['split'],array=plan['recording'],
                ref_words=scored['raw']['reference_words'],crops=audit['crops'],
                ref_speakers=audit['reference_speakers'],estimated_speakers=audit['estimated_speakers'],
                unenrolled_ref_speakers=len(missing),unenrolled_ref_words=sum(missing.values()),
                unenrolled_ids=','.join(sorted(missing)),rttm_sha256=plan['rttm'],score_sha256=audit['scoring'],
                audit_sha256=digest(folder/'error_audit.json'))
    bounds={}
    for arm in ('raw','separated'):
        s=scored[arm]
        a=audit['models'][arm]
        if s['reference_words']!=result['ref_words'] or s['crops']!=result['crops'] or s['reference']!=scored['raw']['reference']:
            raise ValueError('Unpaired denominator')
        if s['inputs']!=digest(folder/arm/'inputs.jsonl') or a['ledger']!=digest(folder/arm/'error_tokens.jsonl'):
            raise ValueError('Evidence changed')
        bounds[arm]=[(r['speaker'],r['slot'],r['start_sample'],r['end_sample']) for r in read_jsonl(folder/arm/'inputs.jsonl')]
        tokens=read_jsonl(folder/arm/'error_tokens.jsonl')
        correct={r['mapped_reference'] for r in tokens if r['error']=='correct'}
        none=sorted(set(audit['reference_words_by_speaker'])-correct)
        for k in ('errors','insertions','deletions','substitutions','tcpWER','cpWER'):
            result[arm+'_'+k]=s[k]
        assert s['errors']==sum(s[k] for k in ('insertions','deletions','substitutions'))
        assert all(s[k]==a['official'].get(k,0) for k in ('insertions','deletions','substitutions'))
        for k in ('duplicate_pairs','insertions_in_duplicate_pairs','reference_supported_other_speaker_copies'):
            result[arm+'_'+k]=a[k]
        result[arm+'_speakers_no_correct_word']=len(none)
        result[arm+'_no_correct_word_ids']=','.join(none)
    if bounds['raw']!=bounds['separated']:
        raise ValueError('Different estimated enrollment, slot, or crop boundaries')
    result['gain_pp']=100*(result['raw_tcpWER']-result['separated_tcpWER'])
    return result


def aggregate(rows):
    words=sum(r['ref_words'] for r in rows)
    result=dict(meetings=len(rows),improved=sum(r['gain_pp']>0 for r in rows),words=words,
                ref_speakers=sum(r['ref_speakers'] for r in rows),unenrolled_speakers=sum(r['unenrolled_ref_speakers'] for r in rows),
                crops=sum(r['crops'] for r in rows))
    for arm in ('raw','separated'):
        output={k:sum(r[arm+'_'+k] for r in rows) for k in ('errors','insertions','deletions','substitutions',
                 'duplicate_pairs','insertions_in_duplicate_pairs','speakers_no_correct_word','reference_supported_other_speaker_copies')}
        rates=[r[arm+'_tcpWER'] for r in rows]
        output.update(pooled=output['errors']/words,macro=float(np.mean(rates)),minimum=min(rates),maximum=max(rates))
        result[arm]=output
    result['pooled_gain_pp']=100*(result['raw']['pooled']-result['separated']['pooled'])
    if len(rows)>1:
        counts=np.array([[r['ref_words'],r['raw_errors']-r['separated_errors']] for r in rows])
        draw=np.random.default_rng(2026).integers(len(rows),size=(4000,len(rows)))
        b=counts[draw].sum(axis=1)
        result['paired_gain_CI95_pp']=np.quantile(100*b[:,1]/b[:,0],[.025,.975]).tolist()
    return result


def main():
    plan=read(PLAN)
    lock=read(LOCK)
    if plan['original_freeze']!=digest(LOCK) or any(digest(p)!=h for p,h in lock['file_sha256'].items()):
        raise ValueError('Original model or inference protocol changed')
    exposure={s:set() for s in [plan['earlier_test'],*plan['order']]}
    for root,dirs,_ in os.walk('results/metrics'):
        if not Path(root).is_relative_to(MODEL):
            for s in exposure.keys() & set(dirs):
                exposure[s].add('/'.join(Path(root).parts[2:4]))
    save(OUT/'exposure_audit.json',dict(plan=digest(PLAN),original_freeze=digest(LOCK),
         excluded_count=len(lock['excluded']),eligible_count=lock['eligible_count'],
         other_named_result_directories={s:sorted(v) for s,v in exposure.items()},
         scope='Directory inventory supplements the frozen exclusions. Other methods and raw ASR previously processed these release-test recordings.'))
    for sid in plan['order']:
        marker=read(OUT/(sid+'.json'))
        if marker['plan']!=digest(PLAN) or any(digest(f)!=h for f,h in marker['artifacts'].items()):
            raise ValueError('Meeting not certified')
    rows=[meeting('MTG_32000','debug'),meeting('MTG_30932','development'),meeting(plan['earlier_test'],'earlier_independent')]
    rows.extend(meeting(s,'additional_independent') for s in plan['order'])
    if len({r['session'] for r in rows})!=len(rows):
        raise ValueError('Overlapping cohorts')
    with TABLE.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(OUT/'scores.json',dict(cohort_sha256=digest(PLAN),table_sha256=digest(TABLE),source_sha256=digest(__file__),
         cohorts={k:aggregate(v) for k,v in [('fresh',rows[3:]),('earlier',rows[2:3]),('all_independent',rows[2:])]},
         speaker_definition='A reference speaker with no positive-overlap match to an estimated track after whole-meeting optimal assignment. Separately count reference speakers with zero correct aligned ASR words.',
         duplicate_definition='Identical normalized words on different ASR speaker tracks with positive time overlap. Pairs can share a word; participating insertion tokens count once.',
         uncertainty='Paired whole-meeting bootstrap, 4000 draws, seed 2026, very few meetings; descriptive.'))


if __name__=='__main__':
    main()
