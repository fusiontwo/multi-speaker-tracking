"""Collect native Trainer timing from authenticated completed AMI cut groups, including resumed groups."""
import ast
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

from dicow_runs import base, cuts, root
from native_speaker_batches import speaker_pairs


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def measure(folder, mode):
    scores_file=folder/'score.json'
    if not scores_file.is_file():
        return None
    expected=read(scores_file)
    assert expected['recordings']==16
    seen=set()
    groups=[]
    for receipt in sorted(folder.glob('group-*/attempt-*/completed.json')):
        attempt=receipt.parent
        release=read(receipt)
        table=attempt/release['report']
        assert sha(table)==release['sha256']
        with table.open() as stream:
            scores=list(csv.DictReader(stream))
        cutset=attempt/('reference.jsonl.gz' if mode=='oracle' else 'diarization.jsonl.gz')
        examples=cuts(cutset)
        ids={r['recording']['id'] for r in examples}
        assert ids=={r['session_id'] for r in scores} and not (ids & seen)
        seen.update(ids)
        batches=speaker_pairs(examples)
        targets=sum(map(len,batches))
        log=attempt/'decode.log'
        with log.open() as stream:
            metric,=[ast.literal_eval(line.removeprefix('Metrics ')) for line in stream if line.startswith('Metrics {')]
        assert int(metric['test_reference_tcp_errors'])==sum(int(r['tcp_errors']) for r in scores)
        assert int(metric['test_reference_tcp_length'])==sum(int(r['tcp_length']) for r in scores)
        elapsed=metric['test_reference_runtime']
        assert elapsed>0
        provenance=attempt/'decode/batch-origins.jsonl'
        origins=Counter()
        if provenance.is_file():
            rows=[json.loads(line) for line in provenance.read_bytes().splitlines()]
            assert [r['batch'] for r in rows]==list(range(len(batches)))
            origins.update(r['mode'] for r in rows)
        earlier=attempt/'reused-group.json'
        if earlier.is_file():
            original=Path(read(earlier)['original'])
            assert sha(original/'decode.log')==sha(log)
            assert sha(original/'completed.json')==read(earlier)['receipt_sha256']
        groups.append(dict(group=attempt.parent.name,sessions=sorted(ids),targets=targets,batches=len(batches),
                           origins=dict(origins),imported_from_same_environment=str(original) if earlier.is_file() else None,
                           trainer_seconds=elapsed,receipt_minus_command_seconds=(receipt.stat().st_mtime_ns-(attempt/'command.json').stat().st_mtime_ns)/1e9,
                           evaluator_log_sha256=sha(log),csv_sha256=release['sha256'],runtime_sha256=sha(attempt/'decode/runtime.json')))
    assert len(seen)==16
    total=sum(g['trainer_seconds'] for g in groups)
    targets=sum(g['targets'] for g in groups)
    return dict(run=folder.name,completed_score_sha256=sha(scores_file),meetings=len(seen),targets=targets,
                trainer_seconds=total,trainer_hours=total/3600,targets_per_trainer_hour=3600*targets/total,
                groups=groups)


def main():
    result={}
    for channel in ('sdm','ihm'):
        for mode in ('oracle','diar','diar-direct'):
            for role in ('primary','independent'):
                folder=root/'outputs'/(f'dicow-ami-{channel}-{mode}-ctc-native' if role=='primary' else f'dicow-independent-ami-{channel}-{mode}-native')
                stats=measure(folder,mode)
                if stats is not None:
                    result[folder.name]=stats
    assert 'dicow-ami-sdm-oracle-ctc-native' in result
    out=base/'evidence/inputs/dicow-ami-native-runtime.json'
    temp=out.with_suffix('.pending')
    temp.write_text(json.dumps(dict(runs=result,scope='Trainer wall time in each completed native evaluation call on the RTX 5080, outside the GPU lock wait. Includes runtime-reported data loading and scoring. Receipt timestamp differences can also include delayed recovery. A completed group borrowed within the same clean environment is counted once for its condition. Restored batch timings refer to that invocation only.'),indent=2)+'\n')
    temp.replace(out)
    for name,stats in result.items():
        print(name,stats['targets'],round(stats['trainer_seconds'],4),round(stats['trainer_hours'],4))


if __name__=='__main__':
    main()
