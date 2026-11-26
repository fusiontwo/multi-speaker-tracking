"""Materialize consecutive questions without changing any original speaker mask or decode batch."""
import argparse
from copy import deepcopy
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
source = root/'data/manifests/notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset_qa.jsonl.gz'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load_cuts(path):
    with gzip.open(path,'rt') as stream:
        return [json.loads(line) for line in stream]


def inventory(cuts):
    return [(cut['id'], speaker, question) for cut in cuts for speaker, questions in cut['custom']['speakers'].items()
            for question in questions]


@lru_cache(maxsize=1)
def roster():
    proof = json.loads((base/'evidence/inputs/dixtral-batch-padding.json').read_bytes())
    assert sha(source) == proof['cutset_sha256']
    cuts = load_cuts(source)
    ordered = inventory(cuts)
    assert len(cuts) == 160 and proof['batch_size'] == 4 and len(ordered) % 4 == 0
    return proof, {c['id']:c for c in cuts}, ordered


def prepare_batches(dest, starts):
    proof, by_id, ordered = roster()
    size = proof['batch_size']
    assert starts and list(starts) == sorted(set(starts))
    assert all(s % size == 0 and 0 <= s <= len(ordered)-size for s in starts)
    start, end = starts[0], starts[-1] + size
    desired = [row for s in starts for row in ordered[s:s+size]]
    shards, origins = {}, {}
    for cut_id, speaker, question in desired:
        assert speaker == question['speaker']
        if cut_id not in shards:
            cut = deepcopy(by_id[cut_id])
            cut['custom']['speakers'] = {}
            shards[cut_id] = cut
            raw = Path(cut['recording']['sources'][0]['source'])
            origins[cut_id] = dict(path=str(raw), sha256=sha(raw))
        shards[cut_id]['custom']['speakers'].setdefault(speaker, []).append(question)
    assert inventory(shards.values()) == desired
    if start == proof['first_index'] and len(starts) == 1:
        for (uid, speaker, q), probed in zip(desired, proof['rows'], strict=True):
            assert (uid, speaker, q['prompt']) == (proof['recording'], probed['speaker'], probed['prompt'])
            assert origins[uid]['sha256'] == proof['raw_audio_sha256']
    dest.mkdir(parents=True, exist_ok=True)
    target = dest/'reference.jsonl.gz'
    payload = ''.join(json.dumps(cut,ensure_ascii=False)+'\n' for cut in shards.values()).encode()
    if target.exists():
        assert gzip.decompress(target.read_bytes()) == payload
    else:
        with target.with_suffix('.partial').open('xb') as stream:
            stream.write(gzip.compress(payload,mtime=0))
        target.with_suffix('.partial').replace(target)
    report = dict(full_cutset_sha256=proof['cutset_sha256'], original_question_count=len(ordered),
                  start=start, end=end, batch_size=size, raw_recordings=origins, selected_cutset_sha256=sha(target))
    if list(starts) != list(range(start,end,size)):
        report['batch_starts'] = list(starts)
    identity = dest/'subset.json'
    if identity.exists():
        assert json.loads(identity.read_bytes()) == report
    else:
        identity.write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination',type=Path)
    parser.add_argument('--start',type=int,default=1428)
    parser.add_argument('--count',type=int,default=4)
    args = parser.parse_args()
    if args.count <= 0 or args.count % 4:
        parser.error('count must be a positive multiple of the native batch size 4')
    print(prepare_batches(args.destination,range(args.start,args.start+args.count,4)))
