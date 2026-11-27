"""Snapshot completed, uniquely identified samples in the long-running evaluation queues."""
import csv
from collections import Counter
from datetime import datetime
from functools import cache
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
outputs = base / '.artifacts/outputs'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


@cache
def archived_predictions():
    return {r['member']:r['raw_sha256'] for r in read(base/'evidence/execution-members.json')
            if r['member'].startswith('outputs/moss-')}


def collect(folder):
    records = {}
    extras = {}
    if folder.name.startswith('arraydps-'):
        seconds = 0
        counts = Counter()
        for path in sorted(folder.glob('[0-9][0-9][0-9][0-9]/trial[0-4]/recordings.json')):
            trial = read(path)
            assert trial['steps'] == 400 and (path.parent/'reference_channel.npz').is_file()
            uid = path.parent.relative_to(folder).as_posix()
            records[uid] = digest(path)
            counts[path.parent.parent.name] += 1
            seconds += trial['inference_seconds']
        extras = dict(five_trials_completed=sum(v == 5 for v in counts.values()), seconds=seconds)
    elif folder.name.startswith('moss-'):
        pattern = 'R*_M*_MS*.json' if 'ali' in folder.name else 'val_*.json'
        for path in folder.glob(pattern):
            row = read(path)
            assert row['raw_text'] and row['generation']['generated_tokens'] > 0 and row['input_sha256']
            records[path.stem] = digest(path)
            seal = path.with_suffix('.prediction.sha256')
            expected = seal.read_text().strip() if seal.is_file() else archived_predictions()['outputs/'+folder.name+'/'+path.name]
            assert records[path.stem] == expected
    elif folder.name.startswith('diarizen-'):
        for row in read(folder/'recordings.json'):
            uid = row['uri']
            assert uid not in records
            records[uid] = digest(folder/(uid+'.rttm'))
            assert records[uid] == row['output_sha256']
    elif folder.name.startswith('community-'):
        for path in (folder/'native-details').glob('*.json'):
            assert read(path)['uri'] == path.stem
            records[path.stem] = digest(path)
    elif folder.name.startswith('dixtral-native-qa'):
        for path in folder.glob('group-*/completed.json'):
            row = read(path)
            predictions = path.parent/'decode/test/qa_results.json'
            assert digest(predictions) == row['predictions_sha256']
            ids = [str(start+i) for start in row['batch_starts'] for i in range(4)]
            assert len(ids) == row['questions']
            for uid, answer in zip(ids, read(predictions), strict=True):
                assert uid not in records
                records[uid] = hashlib.sha256(json.dumps(answer,sort_keys=True).encode()).hexdigest()
    else:
        for path in folder.glob('group-*/attempt-*/completed.json'):
            row = read(path)
            if 'report' in row:
                report = path.parent/row['report']
                expected = row['sha256']
            else:
                report, = path.parent.glob('decode/**/all_session_wer.csv')
                expected = row['native_csv_sha256']
            assert digest(report) == expected
            with report.open() as stream:
                for result in csv.DictReader(stream):
                    uid = result['session_id']
                    assert uid not in records
                    records[uid] = expected
    signature = hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    return dict(count=len(records), ordered_id_hash_pairs_sha256=signature, **extras), records


def main():
    names = ['dixtral-native-qa','dixtral-native-qa-independent','dixtral-asr-lsmix-1-primary',
             'dixtral-asr-lsmix-1-independent','dicow-lsmix-1-oracle-ctc-native',
             'dicow-independent-lsmix-1-oracle-native','moss-ali-mean','moss-alimeeting-independent',
             'moss-aishell-original','moss-aishell-original-independent','moss-google-independent',
             'community-benchmark-independent-voxconverse','diarizen-v2-independent-nsf',
             'diarizen-v2-independent-voxconverse']
    names += [f'arraydps-table{table}-{env}' for table in [2,4,5,7] for env in ['primary','independent']]
    qa_names=['dixtral-native-qa-torch210','dixtral-native-qa-torch210-independent']
    names.extend(n for n in qa_names if (outputs/n).is_dir())
    for env in ('primary', 'independent'):
        name = f'dixtral-asr-torch210-lsmix-1-{env}'
        if (outputs/name).is_dir():
            names.append(name)
    rows = {}
    question_sets = {}
    for name in names:
        folder = outputs/name
        assert folder.is_dir() or name in ('arraydps-table5-independent','arraydps-table7-independent')
        rows[name], records = collect(folder)
        if name.startswith('dixtral-native-qa'):
            question_sets[name]=records
    a, b = [question_sets[n] for n in ('dixtral-native-qa','dixtral-native-qa-independent')]
    common = a.keys() & b.keys()
    master = base/'master_evaluation.csv'
    with master.open() as stream:
        conditions = {}
        for metric in csv.DictReader(stream):
            uid = metric['condition_id']
            state = (metric['previous_status_1033'],metric['status'])
            assert conditions.setdefault(uid,state) == state
    assert len(conditions) == 149
    now = datetime.now().astimezone()
    model_file = base/'evidence/model-status.csv'
    with model_file.open() as stream:
        models = list(csv.DictReader(stream))
    snapshot = dict(captured_at=now.isoformat(),master_sha256=digest(master),model_status_sha256=digest(model_file),
                    models=models,condition_counts=dict(Counter(s for _,s in conditions.values())),
                    new_pass=[k for k,(old,s) in conditions.items() if old != 'PASS' and s == 'PASS'],
                    revoked_pass=[k for k,(old,s) in conditions.items() if old == 'PASS' and s != 'PASS'],
                    outputs=rows, common_qa_questions=len(common), unequal_qa_answers=sum(a[k]!=b[k] for k in common))
    if all(n in question_sets for n in qa_names):
        a,b=[question_sets[n] for n in qa_names]
        paired=a.keys() & b.keys()
        snapshot['torch210_common_qa_questions']=len(paired)
        snapshot['torch210_unequal_qa_answers']=sum(a[k]!=b[k] for k in paired)
    target = base/'evidence/inputs'/f"progress-{now:%Y%m%d-%H%M%S}.json"
    with target.open('x') as stream:
        json.dump(snapshot,stream,indent=2)
        stream.write('\n')
    print(target)
    for name, row in rows.items():
        print(name,row['count'],row.get('five_trials_completed',''),round(row.get('seconds',0),2))


if __name__ == '__main__':
    main()
