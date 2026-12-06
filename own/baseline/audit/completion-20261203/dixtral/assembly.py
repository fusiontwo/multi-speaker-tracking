"""Check the frozen native scorer boundary for duplicate target rows and the known Plaza suffix."""
import ast
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
SRC=ROOT/'.artifacts/src/dixtral'
COMMIT='5f5a57f1b99cea3d5cb3bedd80f0efd470b0e453'
WEIGHTS='83d1ee5649097e4b6c0bd711080aa0cabadd96db'
LEDGER=ROOT/'audit/dixtral-meeting-followup/asr-meetings.jsonl'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked_file(name):
    contents=(SRC/name).read_bytes()
    assert contents==subprocess.check_output(['git','-C',str(SRC),'show',COMMIT+':'+name])
    return contents


def same_whole_cut(cut,rows):
    speakers={s['speaker'] for s in cut['supervisions']}
    assert cut['type']=='MonoCut'
    sr=cut['recording']['sampling_rate']
    def samples(t):
        return int(Decimal(round(float(t)*sr,8)).quantize(0,rounding=ROUND_HALF_UP))
    expected_start=Decimal(float(cut['start']))
    expected_end=Decimal((samples(cut['start'])+samples(cut['duration']))/sr)
    roster=Counter(r['speaker'] for r in rows)
    return dict(unique_roster=roster==Counter({s:1 for s in speakers}),
                exact_times=all(r['start_time']==expected_start and r['end_time']==expected_end for r in rows),
                correct_id=all(r['session_id']==cut['recording']['id'] for r in rows))



def main():
    runtime_sources={}
    receipts={}
    counts={}
    plaza=None
    source={f:sha(checked_file(f)) for f in ['src/utils/evaluation.py','src/utils/general.py','src/utils/wer_utils.py','src/data/postprocess.py']}
    evaluation=ast.parse((SRC/'src/utils/evaluation.py').read_text())
    process=next(n for n in evaluation.body if isinstance(n,ast.FunctionDef) and n.name=='process_session')
    assert sum(isinstance(n,ast.Yield) for n in ast.walk(process))==1
    detector=runpy.run_path(str(SRC/'src/data/postprocess.py'))['truncate_at_repeating_ngram']
    for n,detected in [(6,True),(11,False)]:
        synthetic=' '.join(['prefix']+['w'+str(i) for i in range(n)]*15)
        assert (detector(synthetic)!=synthetic)==detected
    fake=dict(id='distinct-cut-id',type='MonoCut',recording=dict(id='c',sampling_rate=16000),start=Decimal('1'),duration=Decimal('3'),supervisions=[dict(speaker='h')])
    row=dict(speaker='h',session_id='c',start_time=1,end_time=4,words='x')
    assert all(same_whole_cut(fake,[row]).values())
    assert not same_whole_cut(fake,[row,row])['unique_roster']
    assert not same_whole_cut(fake,[dict(row,end_time=3)])['exact_times']
    assert sha(LEDGER.read_bytes())=='41fd43ea80cb28170dcb3573b83c8d836a99ea7efc24fd42b759e73e5fc77eae'
    for line in LEDGER.read_bytes().splitlines():
        meeting=json.loads(line)
        group=counts.setdefault(meeting['dataset'],Counter())
        for item in meeting['cuts']:
            p=ROOT/item['scored_files']
            attempt=p.parents[4]
            runtime=(attempt/'runtime.json').read_bytes()
            run=json.loads(runtime)
            assert (run['code'],run['checkpoint'],run['device'],run['source_modified'])==(COMMIT,WEIGHTS,'cuda',False)
            raw=(attempt/'reference.jsonl.gz').read_bytes()
            runtime_sources[str(attempt.relative_to(ROOT))]=dict(runtime_sha256=sha(runtime),cut_manifest_sha256=sha(raw))
            uid=item['cut']
            inputs=[v for line in gzip.decompress(raw).splitlines() if (v:=json.loads(line,parse_float=Decimal))['id']==uid]
            cut,=inputs
            left=(p/'tcp_wer_hyp.json').read_bytes()
            right=(p/'tc_orc_wer_hyp.json').read_bytes()
            assert sha(left)==item['hyp_sha256']
            rows=json.loads(left,parse_float=Decimal)
            assert set(item['masks'])=={v['speaker'] for v in cut['supervisions']}
            checks=same_whole_cut(cut,rows)
            checks['both_export_bytes']=left==right
            group.update(cuts=1,target_rows=len(rows),**{k:int(v) for k,v in checks.items()})
            assert uid not in receipts
            receipts[uid]=dict(runtime=str(attempt.relative_to(ROOT)),tcp_sha256=sha(left),tc_orc_sha256=sha(right),rows=len(rows),checks=checks)
            if uid=='sdm_MTG_32069_sc_plaza_0-61':
                w,=[v['words'] for v in rows if v['speaker']=='Beth']
                tokens=w.split()
                phrase='it is a bit worrying that i mean it is just'.split()
                assert tokens[41:]==(phrase*360)[:len(tokens)-41]
                suffix=tokens[41:]
                periods=[n for n in range(1,12) if suffix[n:]==suffix[:-n]]
                plaza=dict(whole_cut_rows=len(rows),beth_rows=1,beth_words=len(tokens),periodic_words=len(suffix),
                           full_copies=len(suffix)//len(phrase),least_normalized_period=min(periods),
                           native_filter_on_archived_normalized_text_same=detector(w)==w)
    assert plaza and len(receipts)==270
    assert all(all(c['checks'].values()) for c in receipts.values())
    assert [(counts[k]['cuts'],counts[k]['target_rows']) for k in ['ami-sdm','nsf']]==[(110,423),(160,758)]
    report=dict(hypothesis='H-DIX-ARCHIVED-ASSEMBLY',commit=COMMIT,weights=WEIGHTS,ledger_sha256=sha(LEDGER.read_bytes()),
                registration_sha256=sha((HERE/'assembly-registration.md').read_bytes()),verifier_sha256=sha(Path(__file__).read_bytes()),
                sources=source,counts=counts,plaza=plaza,runtimes=runtime_sources,cuts=receipts)
    dest=HERE/'assembly.json'
    pending=dest.with_suffix('.pending')
    pending.write_text(json.dumps(report,indent=1)+'\n')
    pending.replace(dest)
    print(counts,plaza)

if __name__=='__main__':
    main()
