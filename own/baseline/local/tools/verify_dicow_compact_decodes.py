"""Verify the 30-second raw regression and the failed LibriSpeechMix group's recovery."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

from dicow_runs import base, cuts, root, verify_decoder_inputs


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def one(folder,name):
    path,=folder.rglob(name)
    return path


def csv_rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def pilot():
    folders=[root/'outputs'/n for n in ('dicow-paper-ctc-fixed-pilot','dicow-compact-ctc-ami-pilot','dicow-compact-release-ami-pilot')]
    reference=root/'data/manifests/ami/pilot.jsonl.gz'
    row,=cuts(reference)
    wave=Path(row['recording']['sources'][0]['source'])
    assert row['duration']==30.0
    result=dict(reference_sha256=sha(reference),audio_sha256=sha(wave),cut=row['id'],duration_seconds=row['duration'],runs=[])
    tables=[]
    for folder in folders:
        files={name:sha(one(folder,name)) for name in ('ref.json','tcp_wer_hyp.json','tc_orc_wer_hyp.json','all_session_wer.csv')}
        table,=csv_rows(one(folder,'all_session_wer.csv'))
        tables.append({k:v for k,v in table.items() if not k.endswith('_json')})
        record=dict(folder=folder.name,files=files,config_sha256=sha(one(folder,'.hydra/config.yaml')),
                    tcp_errors=int(table['tcp_errors']),tcp_length=int(table['tcp_length']))
        if (folder/'runtime.json').exists():
            record.update(runtime=read(folder/'runtime.json'),memory=read(folder/'cuda-memory.json'))
        result['runs'].append(record)
    for key in ('ref.json','tcp_wer_hyp.json','tc_orc_wer_hyp.json'):
        assert len({r['files'][key] for r in result['runs']})==1
    assert tables[0]==tables[1]==tables[2] and int(tables[0]['tcp_errors'])==32 and int(tables[0]['tcp_length'])==111
    return result


def recovery():
    import meeteval
    group=root/'outputs/dicow-lsmix-1-oracle-ctc/group-00000'
    succeeded,=(p.parent for p in group.glob('attempt-*/completed.json'))
    before=[]
    recovered=cuts(succeeded/'reference.jsonl.gz')
    assert len(recovered)==len({r['id'] for r in recovered})==32
    verify_decoder_inputs(succeeded,succeeded/'reference.jsonl.gz',recovered,None)
    for attempt in sorted(p.parent for p in group.glob('attempt-*/failed.json')):
        assert cuts(attempt/'reference.jsonl.gz')==recovered
        msg=(attempt/'decode.log').read_text(errors='replace')
        error=next(s for s in msg.splitlines() if s.startswith('torch.OutOfMemoryError'))
        before.append(dict(name=attempt.name,log_sha256=sha(attempt/'decode.log'),error=error,
                           memory=read(attempt/'decode/cuda-memory.json')))
    report=succeeded/read(succeeded/'completed.json')['report']
    rows=csv_rows(report)
    assert len(before)>=2 and len(rows)==32
    assert {r['session_id'] for r in rows}=={c['recording']['id'] for c in recovered}
    official=read(base/'evidence/inputs/librispeech-test-clean.json')
    sources={c['recording']['id']:c['recording']['sources'][0]['source'] for c in recovered}
    recordings=[]
    for row in rows:
        uid=row['session_id']
        wav=Path(sources[uid])
        relative=wav.relative_to(root/'data/libri-verified').as_posix()
        assert sha(wav)==official['files'][relative]
        folder=report.parent/'wer'/uid
        ref,hyp=folder/'ref.json',folder/'tcp_wer_hyp.json'
        scored=meeteval.wer.tcpwer(reference=meeteval.io.load(ref),hypothesis=meeteval.io.load(hyp),collar=5)[uid]
        for key in ('errors','length','insertions','deletions','substitutions'):
            assert getattr(scored,key)==int(row['tcp_'+key])
        recordings.append(dict(recording=uid,raw_audio_sha256=official['files'][relative],reference_sha256=sha(ref),
                               hypothesis_sha256=sha(hyp),tcp_errors=scored.errors,tcp_length=scored.length))
    return dict(failed_attempts=before,success=succeeded.name,recordings=len(rows),report_sha256=sha(report),
                tcp_errors=sum(int(r['tcp_errors']) for r in rows),tcp_length=sum(int(r['tcp_length']) for r in rows),
                memory=read(succeeded/'decode/cuda-memory.json'),runtime=read(succeeded/'decode/runtime.json'),
                verification_python=sys.executable,raw_recordings=recordings)


def feature_cache():
    before,after=[root/'outputs'/name for name in ('dicow-compact-release-ami-pilot','dicow-feature-cache-ami-pilot')]
    baseline=read(before/'runtime.json')
    candidate=read(after/'runtime.json')
    cache_digest=candidate.pop('feature_cache_sha256')
    assert cache_digest==sha(base/'recipes/dicow_cached_eval.py') and candidate==baseline
    probe=base/'evidence/inputs/dicow-feature-cache-inputs.json'
    frontend=read(probe)
    assert frontend['cache_code_sha256']==cache_digest and len(frontend['rows'])==4
    references=cuts(root/'data/manifests/ami/pilot.jsonl.gz')
    reference,=references
    assert reference['duration']==30
    hashes={}
    reports=[]
    for folder in (before,after):
        files={f:sha(one(folder,f)) for f in ('tcp_wer_hyp.json','tc_orc_wer_hyp.json','ref.json')}
        hashes[folder.name]=files
        row,=csv_rows(one(folder,'all_session_wer.csv'))
        reports.append({k:v for k,v in row.items() if not k.endswith('_json')})
    assert hashes[before.name]==hashes[after.name] and reports[0]==reports[1]
    assert int(reports[0]['tcp_errors'])==32 and int(reports[0]['tcp_length'])==111
    return dict(source_commit=baseline['git'],checkpoint_revision=baseline['weights'],feature_cache_sha256=cache_digest,
                input_probe_sha256=sha(probe),audio_sha256=sha(Path(reference['recording']['sources'][0]['source'])),
                reports=reports,outputs=hashes,device_memory=[read(p/'cuda-memory.json') for p in (before,after)])


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--group',action='store_true')
    parser.add_argument('--feature-cache',action='store_true')
    args=parser.parse_args()
    if args.feature_cache:
        cached=feature_cache()
        filename=base/'evidence/inputs/dicow-feature-cache-decode.json'
        filename.write_text(json.dumps(cached,indent=2)+'\n')
        print(cached['outputs'])
        sys.exit(0)
    data=pilot()
    if args.group:
        data['group']=recovery()
    name='dicow-compact-ctc-group.json' if args.group else 'dicow-compact-ctc-pilots.json'
    (base/'evidence/inputs'/name).write_text(json.dumps(data,indent=2)+'\n')
    print(name,'raw hypotheses and error counts match')
