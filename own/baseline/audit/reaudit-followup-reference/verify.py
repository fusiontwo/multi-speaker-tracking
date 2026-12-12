"""Independent reference verification. The default checks the issued registry; --issue creates it once."""
import argparse
import ast
import csv
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
ARCHIVE = (BASE/'.artifacts').resolve()
REGISTRY = HERE/'reference_registry.json'
AUTHOR = 'https://github.com/X-LANCE/MSDWILD'
REV = 'b9f97946f7001e86f643d893811fbded918407bc'
PIN = '07a09b42ff1c8e78fb6407511aa5efefacc1e481'
BLANK = '241d6e746031c0b81afc8450ffbfc362dfb1b429'
SCORED = '03904f9fa9a936c281a959b4bc59c55f43d43896'
BENCH = '67a2e1ae8bd5537beeff9345e07739b40d41417d'
ORIGINAL = {'reaudit-community':'e623aec78544385d0fe8e727a6af3f1f3d53aff0c8c2b931c2cdabd53e3ca14d',
            'reaudit-diarizen':'5cfb2fc342a90fc992a332882a9ac7b8ecb55cb8780c2f979bdcbd2ad2f2224e'}
PLACEHOLDER = b'G00000000'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(data):
    return hashlib.sha1(b'blob %d\0'%len(data)+data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def git(repo,*args):
    return subprocess.check_output(['git','-C',repo,*args])


def local(commit,path):
    return git(BASE,'show',f'{commit}:./{path}')


def keyed(rows,key):
    rows=list(rows)
    mapping={row[key]:row for row in rows}
    assert len(mapping)==len(rows)
    return mapping


def stamp(seconds):
    return datetime.fromtimestamp(seconds,timezone.utc).isoformat()


def timeline():
    prefix=git(BASE,'rev-parse','--show-prefix').decode().strip()
    records=[]
    for earlier,later in [(PIN,BLANK),(BLANK,SCORED),(SCORED,BENCH)]:
        git(BASE,'merge-base','--is-ancestor',earlier,later)
    for commit in (PIN,BLANK,SCORED):
        score_path='evidence/results.csv'
        ledger=local(commit,score_path)
        row,=[r for r in csv.DictReader(io.StringIO(ledger.decode())) if r['model']=='community'
              and r['dataset']=='MSDWild few.val' and r['metric']=='DER_percent']
        assert float(row['published'])==22.8
        if commit==SCORED:
            assert row['evidence']=='community-msdwild' and row['status']=='SCORE_MISMATCH'
            assert float(row['observed'])==read(ARCHIVE/'outputs/community-msdwild/score.json')['DER_percent']
        else:
            assert row['status']=='NOT_EVALUATED' and row['observed']==row['evidence']==''
        records.append(dict(commit=commit,committer_time=git(BASE,'show','-s','--format=%cI',commit).decode().strip(),
                            ledger_git_blob=blob(ledger),row=row))
    files={}
    required={'tools/prepare_diarization_sets.py':["fn='few.val.rttm'", "sha(pub)==lock['references']['few.val']",
                'grouped[line.split()[1]].append(line)', "set(grouped)==set(lock['files'])"],
              'recipes/community_score.py':["reference=load_rttm(files[uid]['ref'])[uid]","'msdwild':490"],
              'recipes/ami.py':['score_recordings(args.output, args.mode, root, pipeline.get_metric())'],
              'locks/msdwild-official.json':[]}
    for path,terms in required.items():
        raw=local(PIN,path)
        assert all(t.encode() in raw for t in terms),path
        files[path]=dict(git_blob=blob(raw),sha256=sha(raw))
    bench_file='recipes/community_benchmark.py'
    ben=local(BENCH,bench_file)
    for term in ("ref = Path(r['ref'])","assert digest(ref) == r['reference_sha256']",
                 "(folder/'truth'/(uid+'.rttm')).symlink_to(reference)","annotation='truth/{uri}.rttm'"):
        assert term.encode() in ben
    old_run=ARCHIVE/'outputs/community-msdwild'
    initial_ref=ARCHIVE/'data/diarization-benchmarks/msdwild'
    run_times={str(p.relative_to(ARCHIVE)):stamp(p.stat().st_mtime) for p in (
               old_run/'command.json', old_run/'score.json', ARCHIVE/'logs/msdwild-prepare.log')}
    before=int(git(BASE,'show','-s','--format=%ct',PIN))
    first_ref=max(p.stat().st_mtime for p in initial_ref.glob('*.rttm'))
    earliest_hyp=min(p.stat().st_mtime for p in old_run.glob('*.rttm'))
    assert first_ref<before<earliest_hyp<=(old_run/'score.json').stat().st_mtime
    return json.loads(local(PIN,'locks/msdwild-official.json')),dict(
        project_prefix=prefix,ledger_chronology=records,pin_files=files,
        pre_benchmark_driver=dict(commit=BENCH,blob=blob(ben),path=bench_file),
        corroborating_file_mtimes=dict(**run_times, latest_prepared_reference=stamp(first_ref),
                                      earliest_raw_hypothesis=stamp(earliest_hyp)))


def split(data,roster=None):
    out=defaultdict(list)
    for line in data.splitlines(keepends=True):
        cols=line.split()
        assert len(cols)==10 and cols[0]==b'SPEAKER'
        uid=cols[1].decode('ascii')
        if roster is None or uid in roster:
            out[uid].append(line)
    return {uid:b''.join(lines) for uid,lines in out.items()}


def author_files(repo,lock):
    assert lock['repo']=='X-LANCE/MSDWILD' and lock['revision']==REV
    tree=git(repo,'ls-tree','-r','--full-tree',REV)
    entries={p.decode():meta.split()[2].decode() for meta,p in
             (line.split(b'\t',1) for line in tree.splitlines())}
    few_path='rttms/few.val.rttm'
    def source(path):
        raw=git(repo,'cat-file','blob',REV+':'+path)
        assert blob(raw)==entries[path]
        return raw
    few=source(few_path)
    assert sha(few)==lock['references']['few.val']=='6f0bb145a42dbd7ce43397ba2bedabf32f8cc71e504dc1815d7fbdf197337942'
    by_uid=split(few)
    assert len(by_uid)==len(lock['files'])==490 and set(by_uid)==set(lock['files'])
    all_rttm=source('rttms/all.rttm')
    assert split(all_rttm,by_uid)==by_uid
    refs={}
    for uid,data in sorted(by_uid.items()):
        path=f'visualization/rttm_per_file/{uid}.rttm'
        assert source(path)==data
        digest=sha(data)
        assert digest not in refs
        refs[digest]=dict(uri=uid,source=f'{AUTHOR}@{REV}:{path}',git_blob=entries[path],
                          derivation=f'Identical upstream per-file blob and original-order rows for {uid} in {few_path}; '
                                     f'few.val reference locked in project commit {PIN} before scoring.',
                          turns=len(data.splitlines()),files=[])
    assert sum(v['turns'] for v in refs.values())==14209
    return by_uid,refs,dict(url=AUTHOR,commit=REV,tree=git(repo,'rev-parse',REV+'^{tree}').decode().strip(),
        commit_time=git(repo,'show','-s','--format=%cI',REV).decode().strip(),
        few_val=dict(path=few_path,git_blob=blob(few),sha256=sha(few)),
        all_rttm=dict(path='rttms/all.rttm',git_blob=blob(all_rttm),sha256=sha(all_rttm)))


def inspect_run(mode,side,roster,expected):
    run=ARCHIVE/'outputs'/('community-benchmark-'+('independent-' if side=='B' else '')+mode)
    protocol=run/'protocol'
    files={p.stem:p for p in (protocol/'truth').glob('*.rttm')}
    csv_path,=run.glob('*.Benchmark.test.csv')
    score=read(run/'score.json')
    run_cfg=read(run/'protocol.json')
    assert sha(csv_path.read_bytes())==score['csv_sha256']
    assert run_cfg['records']==len(roster) and run_cfg['mode']==mode and not run_cfg['pilot']
    assert run_cfg['metric']==score['scorer']=='DiarizationErrorRate'
    assert sha((protocol/'test.uem').read_bytes())==run_cfg['uem_sha256']
    db=(protocol/'database.yml').read_bytes()
    assert sha(db)==run_cfg['registry_sha256']
    for line in (b'annotation: truth/{uri}.rttm',b'uri: test.lst',b'annotated: test.uem'):
        assert line in [l.strip() for l in db.splitlines()]
    uids=(protocol/'test.lst').read_text().splitlines()
    uems=keyed([dict(uid=q[0],lower=float(q[2]),upper=float(q[3])) for q in
                map(str.split,(protocol/'test.uem').read_text().splitlines())],'uid')
    logs=keyed(read(run/'recordings.json'),'uri')
    with csv_path.open() as f:
        rows=list(csv.reader(f))
    assert rows[-1][0]=='TOTAL' and float(rows[-1][1])==score['DER_percent']
    csv_refs=keyed([dict(uid=r[0],reference_s=float(r[2])) for r in rows[3:-1]],'uid')
    native=keyed(read(ARCHIVE/f'data/diarization-benchmarks/{mode}/manifest.json'),'uid')
    assert len(uids)==len(set(uids))==len(roster)
    assert set(uids)==files.keys()==logs.keys()==csv_refs.keys()==uems.keys()==native.keys()==roster
    hypothesis,=run.glob('*.Benchmark.test/rttm')
    assert {p.stem for p in hypothesis.glob('*.rttm')}==roster
    diffs=[]
    for uid,path in files.items():
        data=expected[uid]
        assert path.read_bytes()==data and path.samefile(native[uid]['ref'])
        assert sha(data)==logs[uid]['reference_sha256']==native[uid]['reference_sha256']
        # Each reference turn contributes its duration inside the actual UEM, including overlap.
        lo,hi=uems[uid]['lower'],uems[uid]['upper']
        total=0.
        for l in data.splitlines():
            f=l.split()
            assert f[1].decode()==uid
            onset,dur=float(f[3]),float(f[4])
            total+=max(0.,min(hi,onset+dur)-max(lo,onset))
        diffs.append(abs(csv_refs[uid]['reference_s']-total))
    assert max(diffs)<1e-8
    return files,dict(run=run.name,refs=len(files),unique_roster=len(roster),consumed_sha256_matches=len(logs),
                     max_abs_RTTM_minus_CSV_reference_seconds=max(diffs),csv_sha256=score['csv_sha256'],
                     recording_manifest_sha256=sha((run/'recordings.json').read_bytes()),
                     test_list_sha256=sha((protocol/'test.lst').read_bytes()),database_sha256=sha(db),
                     uem_sha256=run_cfg['uem_sha256'],score_file_mtime=stamp((run/'score.json').stat().st_mtime))


def exclude_ramc(refs):
    decision_file=BASE/'research_baseline/post_hoc_decisions.json'
    dec,=[d for d in read(decision_file)['decisions'] if d['id']=='ramc-two-participant-reference']
    assert dec['model']=='community' and dec['adopted'] is False and dec['result_known_before'].startswith('yes:')
    lock=read(BASE/'locks/ramc-split.json')
    roster={Path(uid).stem for uid in lock['ids']}
    assert len(roster)==len(lock['ids'])==43
    proof=read(BASE/'evidence/inputs/ramc-native-publisher-reference.json')
    pubs,excluded,raw_count,dropped={},set(),0,0
    for uid in sorted(roster):
        name=uid+'.rttm'
        pub=(ARCHIVE/'data/diarization-benchmarks/ramc'/name).read_bytes()
        assert sha(pub)==proof['test_recordings'][uid]['sha256']
        rows=pub.splitlines(keepends=True)
        participants=[l for l in rows if l.split()[7]!=PLACEHOLDER]
        assert len(participants)<len(rows) and len({l.split()[7] for l in participants})==2
        alt=b''.join(participants)
        assert alt==(ARCHIVE/'data/ramc-speaker-reference'/name).read_bytes()
        pubs[uid]=pub
        excluded.update((sha(pub),sha(alt)))
        raw_count+=len(rows)
        dropped+=len(rows)-len(participants)
    assert (raw_count,dropped,len(excluded))==(25370,2358,86) and not excluded.intersection(refs)
    runs=[inspect_run('ramc',s,roster,pubs)[1] for s in 'AB']
    return excluded,dict(decision=dec,decision_file_sha256=sha(decision_file.read_bytes()),roster=len(roster),
        publisher_turns=raw_count,placeholder_turns=dropped,participant_turns=raw_count-dropped,
        excluded_distinct_hashes=len(excluded),runs=runs,registered=0)


def predicate_checks(refs, excluded):
    # Extract only the pure predicate. Importing the script would execute the acceptance suite.
    gate=BASE/'tools/acceptance_test.py'
    module=ast.parse(gate.read_text())
    func,=[f for f in module.body if isinstance(f,ast.FunctionDef) and f.name=='rule_reference']
    scope=dict(Path=Path,hashlib=hashlib)
    exec(compile(ast.Module(body=[func],type_ignores=[]),str(gate),'exec'),scope)
    rule=scope['rule_reference']
    old={}
    for path in sorted((BASE/'audit').glob('reaudit-*/reference_registry.json')):
        if path!=REGISTRY:
            if path.parent.name in ORIGINAL:
                assert sha(path.read_bytes())==ORIGINAL[path.parent.name]
            old.update(read(path)['references'])
    assert not (refs.keys() & old.keys() or excluded & old.keys())
    n=0
    for digest,entry in refs.items():
        assert entry['source'] and entry['derivation'] and len(entry['files'])==2
        record=dict(sha256=digest,source=entry['source'],post_hoc=False)
        for rel in entry['files']:
            assert rule(record,BASE/rel,'DER_percent','DER_percent')==(True,[])
            n+=1
    test=BASE/entry['files'][0]
    assert not rule(None,test,'DER_percent','DER_percent')[0]
    assert not rule(dict(record,post_hoc=True),test,'DER_percent','DER_percent')[0]
    assert not rule(record,test,'DER_percent','WER_percent')[0]
    with tempfile.NamedTemporaryFile(dir=HERE) as f:
        f.write(test.read_bytes()+b' '); f.flush()
        assert not rule(record,f.name,'DER_percent','DER_percent')[0]
    return dict(rule_reference_positive=n,negative_controls_rejected=4,original_registry_sha256=ORIGINAL,
                gate_sha256=sha(gate.read_bytes()),other_registry_digest_collisions=0)


def exact_json(data):
    return (json.dumps(data,indent=2,sort_keys=True)+'\n').encode()


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--upstream',type=Path,help='existing Git object store containing the exact author commit')
    ap.add_argument('--issue',action='store_true',help='create a new registry atomically after all checks')
    args=ap.parse_args()
    if not __debug__: ap.error('validation requires assertions')
    lock,chronology=timeline()
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        repo=args.upstream or Path(tmp)
        if not args.upstream:
            git(repo,'init','-q','--bare')
            git(repo,'fetch','--quiet','--depth=1','--no-tags',AUTHOR+'.git',REV)
        derived,refs,upstream=author_files(repo,lock)
    runs=[]
    for side in 'AB':
        files,run=inspect_run('msdwild',side,set(derived),derived)
        runs.append(run)
        for uid,path in files.items():
            refs[sha(derived[uid])]['files'].append(str(Path('.artifacts')/path.relative_to(ARCHIVE)))
    excluded,ramc=exclude_ramc(refs)
    checks=predicate_checks(refs,excluded)
    registry=dict(auditor='Independent Community reference auditor; did not implement or run either original baseline.',
                  scope='Community-1 MSDWild few.val A/B annotation files only',references=refs)
    data=exact_json(registry)
    receipt=dict(upstream=upstream,chronology=chronology,msdwild=dict(runs=runs,unique_references=len(refs),
        turns=sum(r['turns'] for r in refs.values())),exclusions=dict(ramc=ramc),checks=checks,registry_sha256=sha(data))
    if args.issue:
        if REGISTRY.exists(): raise FileExistsError(REGISTRY)
        # The gate glob can only see the complete file. An existing audit can never be overwritten.
        with tempfile.NamedTemporaryFile(dir=HERE) as f:
            f.write(data); f.flush()
            os.fchmod(f.fileno(),0o644)
            os.link(f.name,REGISTRY)
    assert REGISTRY.read_bytes()==data
    proof=HERE/'verification.json'
    if args.issue:
        proof.write_bytes(exact_json(receipt))
    else:
        assert proof.read_bytes()==exact_json(receipt)
    print(f"{checks['rule_reference_positive']}/980 MSDWild path checks, {len(refs)} distinct new keys, 0 RAMC keys.")


if __name__=='__main__':
    main()
