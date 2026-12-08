"""Re-score the entire Plaza recording after the preselected constant gain."""
import csv
import hashlib
import itertools
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PRIOR = HERE.parent/'completion-20261203/dixtral'
CAPTURE = PRIOR/'run-mq68ljcc'
CORPUS = ROOT/'.artifacts/outputs/dixtral-asr-torch210-nsf-primary'
LOCAL = ROOT/'.artifacts/outputs/dixtral-sprint-rms-20261208/full'
RESULT = HERE/'dixtral-full-gain.json'
COUNTS = ('cp_length', 'cp_errors', 'cp_insertions', 'cp_substitutions', 'cp_deletions')


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def streams(path):
    rows = [json.loads(line) for line in (path/'generated.jsonl').read_text().splitlines()]
    assert len(rows) == 6
    return {(r['cut'], r['speaker']):r for r in rows}


def speaker_words(path):
    grouped = {}
    for row in sorted(read(path), key=lambda r:float(r['start_time'])):
        grouped.setdefault(row['speaker'], []).extend(row['words'].split())
    return grouped


def scores(path):
    from rapidfuzz.distance import Levenshtein
    csvpath, = path.glob('decode/*/0/all_session_wer.csv')
    results = {}
    with csvpath.open() as f:
        for row in csv.DictReader(f):
            folder = csvpath.parent/'wer'/row['session_id']
            ref = speaker_words(folder/'ref.json')
            hyp = speaker_words(folder/'tcp_wer_hyp.json')
            assert len(ref) == len(hyp) == 3
            costs = {r:{h:Levenshtein.distance(ref[r], hyp[h]) for h in hyp} for r in ref}
            minimum = min(sum(costs[r][h] for r,h in zip(ref, order)) for order in itertools.permutations(hyp))
            counts = {k:int(row[k]) for k in COUNTS}
            assert counts['cp_errors'] == minimum == sum(counts[k] for k in COUNTS[2:])
            assert counts['cp_length'] == sum(map(len, ref.values()))
            results[row['session_id']] = dict(counts=counts, edit_distance=costs, reference=sha(folder/'ref.json'),
                hypothesis=sha(folder/'tcp_wer_hyp.json'))
    assert len(results) == 2
    return results


def original():
    corpus = read(CORPUS/'score.json')
    totals = dict.fromkeys(COUNTS, 0)
    index = 0
    for group in corpus['groups']:
        record = read(CORPUS/group['attempt']/'completed.json')
        assert index == group['start'] and group['stop']-index == record['recordings']
        index = group['stop']
        for k in COUNTS:
            totals[k] += record['counts'][k]
    assert index == corpus['cuts'] == 160
    assert totals['cp_errors'] == corpus['cp_errors'] == 60528
    assert totals['cp_length'] == corpus['cp_length'] == 235726
    archived = scores(CAPTURE)
    assert next(g['attempt'] for g in corpus['groups'] if g['start'] == 60) == 'group-00060/attempt-001'
    scored = scores(CORPUS/'group-00060/attempt-001')
    assert archived == scored
    return totals, archived


def summarize(output, proof):
    totals, archived = original()
    measured = scores(output)
    base, changed = streams(CAPTURE), streams(output)
    assert base.keys() == changed.keys() and archived.keys() == measured.keys()
    speakers = {}
    cycle = proof['original_plaza_cycle']
    for (cut, speaker), row in changed.items():
        before = base[cut,speaker]['continuation']
        after = row['continuation']
        assert base[cut,speaker]['prompt'] == row['prompt']
        assert row['max_new_tokens'] == 4000 and (len(after) == 4000 or after[-1] == 2)
        if 'meetup' in cut:
            assert before == after
        if 'plaza' in cut and speaker == 'Beth':
            assert after[:100] == proof['variants']['matched_level']['tokens']
        starts = [i for i in range(len(after)-3*len(cycle)+1) if after[i:i+3*len(cycle)] == cycle*3]
        speakers[f'{cut}/{speaker}'] = dict(original_tokens=len(before), tokens=len(after), eos=after[-1]==2,
            original_cycle_first=starts[:1], same=before==after, decoded_words=len(row['raw'].split()))
    plaza, = [sid for sid in archived if 'plaza' in sid]
    meetup, = [sid for sid in archived if 'meetup' in sid]
    assert archived[meetup] == measured[meetup] and archived[plaza]['reference'] == measured[plaza]['reference']
    pooled = {k:n - archived[plaza]['counts'][k] + measured[plaza]['counts'][k] for k,n in totals.items()}
    assert pooled['cp_length'] == totals['cp_length']
    files = [output/'generated.jsonl', output/'scorer-inputs.jsonl',
             *output.glob('decode/*/0/all_session_wer.csv'), *output.glob('decode/*/0/wer/*/*.json')]
    LOCAL.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for src in files:
        name = src.relative_to(output)
        dst = LOCAL/name
        dst.parent.mkdir(exist_ok=True, parents=True)
        if src != dst:
            shutil.copyfile(src, dst)
        hashes[str(name)] = sha(dst)
    return dict(checkpoint=proof['checkpoint'], source=proof['source'], gain=proof['gain'], gain_db=proof['gain_db'],
        native_prefix_sha256=sha(HERE/'dixtral-native-gain.json'), archive_sha256=sha(CORPUS/'score.json'),
        streams=speakers, archived=archived, measured=measured, official_counts=totals, diagnostic_counts=pooled,
        diagnostic_cpwer_percent=100*pooled['cp_errors']/pooled['cp_length'], raw_files=hashes)


def observe():
    import torch
    sys.path.insert(0, str(HERE))
    from dixtral_gain import inputs, DixtralForConditionalGeneration as Model
    batch, replacement, _, config = inputs()
    proof = read(HERE/'dixtral-native-gain.json')
    assert all(proof[k] == config[k] for k in ('gain','checkpoint','source','original_plaza_cycle'))
    capture = read(CAPTURE/'observed-inputs.json')
    generate = Model.generate
    calls = []
    def apply_gain(model, *args, **kwargs):
        assert not args and not model.training and not model.generation_config.do_sample
        index = len(calls)
        expected = capture['calls'][index]
        assert {k for k,v in kwargs.items() if torch.is_tensor(v)} == set(expected)
        for k,spec in expected.items():
            v = kwargs[k]
            assert v.is_cuda and list(v.shape) == spec['shape'] and str(v.dtype) == spec['dtype']
            raw = v.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy()
            assert hashlib.sha256(raw).hexdigest() == spec['bytes_sha256']
        features = kwargs['input_features'].clone()
        swaps = 0
        for i,(cut, speaker) in enumerate(capture['native_batches'][index]):
            if 'plaza' in cut:
                windows = features[i*12:(i+1)*12]
                assert torch.equal(windows.cpu(), batch['input_features'][12:24])
                windows.copy_(replacement)
                swaps += 1
        calls.append(swaps)
        return generate(model, **dict(kwargs, input_features=features))
    with patch.object(Model,'generate',apply_gain):
        runpy.run_path(str(PRIOR/'observer.py'),run_name='__main__')
    assert calls == [0,1,2]
    report = summarize(Path(os.environ['EXPERIMENT_PATH']), proof)
    pending = RESULT.with_suffix('.pending')
    pending.write_text(json.dumps(report, indent=2)+'\n')
    pending.replace(RESULT)


if __name__ == '__main__':
    if sys.argv[1:] == ['--verify-archive']:
        print(original()[0])
    elif sys.argv[1:] == ['--verify']:
        assert read(RESULT) == summarize(LOCAL, read(HERE/'dixtral-native-gain.json'))
        print('Verified native cpWER and original transcripts')
    else:
        observe()
