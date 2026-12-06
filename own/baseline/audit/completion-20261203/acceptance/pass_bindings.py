"""Rebind each frozen PASS to both raw prediction rosters, current files and recorded scorers."""
import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ART=(ROOT/'.artifacts').resolve()
POLICY_COMMIT='6a920466655a324a0910a4343e3eadd996dc3ede'


def read(p):
    return json.loads(p.read_bytes())


@lru_cache(maxsize=512)
def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def raw_run(path,model):
    if model=='community':
        recordings=(path/'protocol/test.lst').read_text().splitlines()
        predictions=list(path.glob('*.Benchmark.test/rttm/*.rttm'))
    elif model=='diarizen':
        data=read(path/'recordings.json')
        recordings=[r['uri'] for r in data]
        predictions=list(path.glob('*.rttm'))
    else:
        tables=sorted(path.glob('decode/exp/*/*/*/all_session_wer.csv') if model=='dicow' else
                      path.glob('group-*/attempt-*/decode/*/*/all_session_wer.csv'))
        assert tables,path
        recordings=[]
        predictions=[]
        for table in tables:
            with table.open() as stream:
                rows=list(csv.DictReader(stream))
            for row in rows:
                uid=row.get('session_id') or row['']
                recordings.append(uid)
                predictions.append(table.parent/'wer'/uid/'tcp_wer_hyp.json')
    def label(p):
        return p.stem if model in ('diarizen','community') else p.parent.name
    assert len(set(recordings))==len(recordings)==len(predictions) and recordings,path
    assert set(recordings)=={label(p) for p in predictions},path
    digest=hashlib.sha256()
    refs=hashlib.sha256()
    for p in sorted(predictions,key=label):
        assert p.stat().st_size>0, p
        digest.update(f'{label(p)} {checksum(p)}\n'.encode())
        if model in ('dicow','dixtral'):
            ref=p.with_name('ref.json')
            assert ref.stat().st_size>0
            refs.update(f'{label(p)} {checksum(ref)}\n'.encode())
    return dict(run=str(path.relative_to(ROOT)),n=len(recordings),
        ordered_id_set_sha256=hashlib.sha256('\n'.join(sorted(recordings)).encode()).hexdigest(),
        roster_and_prediction_bytes_sha256=digest.hexdigest(),asr_reference_bytes_sha256=refs.hexdigest() if model in ('dicow','dixtral') else None)


def main():
    os.chdir(ROOT)
    protocol=read(ROOT/'official_protocol_manifest.json')
    policy=subprocess.check_output(['git','show',POLICY_COMMIT+':'+subprocess.check_output(
        ['git','rev-parse','--show-prefix'],text=True).strip()+'PROTOCOL.md'])
    assert b'0.10 percentage points' in policy
    timestamp=subprocess.check_output(['git','show','-s','--format=%aI',POLICY_COMMIT],text=True).strip()
    table=ROOT/'research_baseline/paper_faithful/CONDITION_EVIDENCE_20261203.csv'
    master={r['condition_id']:r for r in csv.DictReader((ROOT/'master_evaluation.csv').open()) if r['status']=='PASS'}
    receipt=sorted((ROOT/'evidence/inputs').glob('acceptance-test-20??????-????.json'))[-1]
    checks=read(receipt)['checks']
    rows={}
    models={}
    for r in csv.DictReader(table.open()):
        if r['strict_status']!='PASS':
            continue
        cid,model=r['condition_id'],r['model']
        canonical=protocol['conditions'][cid]
        variant=protocol['models'][model]['checkpoint_variants'][r['checkpoint_key']]
        assert canonical['status']=='PASS' and canonical['independently_measured_all_metrics']
        assert r['checkpoint_revision']==variant['revision'] and r['source_commit']==protocol['models'][model]['commit']
        for f in variant['files']:
            part=Path(f['file'])
            cp=ART/'models'/part if f['model']=='embedding' else ART/'models'/f['model']/part
            assert cp.stat().st_size==f['bytes'] and checksum(cp)==f['sha256'],cp
            models[str(cp)]=f['sha256']
        values=canonical['dataset_evidence_sha256']
        assert values and all(checksum(ROOT/p)==v for p,v in values.items())
        locks=json.loads(r['model_environment_locks'])
        assert len(locks)>=2 and all(checksum(ROOT/p)==v['sha256'] for p,v in locks.items())
        runs=[ROOT/p for p in canonical['run_evidence']]
        assert len(runs)==2 and not runs[0].samefile(runs[1])
        sides=[raw_run(p,model) for p in runs]
        assert sides[0]['ordered_id_set_sha256']==sides[1]['ordered_id_set_sha256']
        external={}
        if model in ('diarizen','community'):
            scorers=[k for k in checks if any(k.endswith(p.name) for p in runs) and 're-score' in k]
        elif model=='dicow':
            key=runs[0].parent.name.split('condition-a-',1)[1]
            scorers=[k for k in checks if k.startswith('dicow: re-score '+key+' ')]
            if not scorers:
                # Eight outside-scope promotions are verified by a separate frozen re-audit.
                report=ROOT/'audit/reaudit-dicow-20261201/out/rescore_tcpwer.json'
                pair=read(report)['runs'][key]
                for tag,run,side in zip('ab',runs,sides,strict=True):
                    proof=pair[tag]
                    assert Path(proof['attempt']).samefile(run)
                    assert proof['tree_sessions_equal'] and proof['totals_equal_record'] and proof['sessions_differing_from_csv']==0
                    assert proof['csv_sessions']==side['n']==pair['sessions']
                    assert (proof['rescored_errors'],proof['rescored_length'])==(proof['record_errors'],proof['record_length'])
                    label=str(report.relative_to(ROOT))+'#/runs/'+key+'/'+tag
                    scorers.append(label)
                    external[label]=dict(ok=True,sha256=checksum(report),errors=proof['rescored_errors'],words=proof['rescored_length'])
        else:
            subset=runs[0].name.removeprefix('dixtral-asr-torch210-').removesuffix('-primary')
            scorers=['dixtral: results.py verification','dixtral: launcher control '+subset+' coverage']
        timing=r['protocol_registration']
        assert len(scorers)>=2 and all((external or checks)[k]['ok'] for k in scorers), (cid,scorers)
        assert timing in ('verified','verified_post_hoc_disclosed')
        metric=master[cid]
        target,bound=Decimal(metric['published_score']),Decimal(metric['allowed_tolerance'])
        assert all(abs(Decimal(metric[f'environment_{s}_score'])-target)<=bound for s in 'ab')
        rows[cid]=dict(model=model,revision=variant['revision'],source_commit=r['source_commit'],sides=sides,
            checkpoint_sha256=json.loads(r['checkpoint_sha256']),dataset_manifest_sha256=values,environment_locks=list(locks),
            source_reference=canonical['metrics'],metric=metric['metric'],target=str(target),allowed_tolerance=str(bound),
            observed=[metric[f'environment_{s}_score'] for s in 'ab'],registration=timing,
            post_hoc_decisions=metric['post_hoc_decisions'],existing_scorer_checks=scorers,separate_reaudit=external)
    assert set(rows)==set(master) and len(rows)==35
    summary=dict(at=datetime.now().astimezone().isoformat(),same_physical_host=True,policy_commit=POLICY_COMMIT,
        policy_registered_at=timestamp,initial_policy_sha256=hashlib.sha256(policy).hexdigest(),verified_checkpoints=models,
        acceptance_receipt_sha256=checksum(receipt),condition_table_sha256=checksum(table),conditions=rows)
    tmp=HERE/'pass-bindings.pending'
    tmp.write_text(json.dumps(summary,indent=1)+'\n')
    tmp.replace(HERE/'pass-bindings.json')


if __name__=='__main__':
    main()
