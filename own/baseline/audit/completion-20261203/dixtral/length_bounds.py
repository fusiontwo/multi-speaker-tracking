"""Bound insertions already forced by the lengths in the retained lexical hypotheses."""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OLD = ROOT/'audit/dixtral-meeting-followup'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def min_insertions(reference, hypothesis):
    # Positive differences equal half of L1 distance plus a permutation-invariant constant.
    # Monotone matching minimizes L1 on the line. Pad absent speakers just as in cpWER.
    size = max(len(reference),len(hypothesis))
    r = sorted([*reference, *([0] * (size-len(reference)))])
    h = sorted([*hypothesis, *([0] * (size-len(hypothesis)))])
    return sum(max(0,y-x) for x,y in zip(r,h,strict=True))


def control():
    for r,h in [([1,5,9],[10,4]),([0,3],[1,1,5]),([2,2],[2,2]),([9,1],[1,9]),([],[3])]:
        n=max(len(r),len(h))
        a=r+[0]*(n-len(r))
        b=h+[0]*(n-len(h))
        exhaustive=min(sum(max(0,hv-rv) for rv,hv in zip(a,v)) for v in itertools.permutations(b))
        assert min_insertions(r,h)==exhaustive


def word_counts(path,digest):
    assert sha(path)==digest
    c=Counter()
    for seg in json.loads(path.read_bytes()):
        c[str(seg['speaker'])]+=len(seg['words'].split())
    return c


def calculate():
    control()
    roster=OLD/'asr-meetings.jsonl'
    assert sha(roster)=='41fd43ea80cb28170dcb3573b83c8d836a99ea7efc24fd42b759e73e5fc77eae'
    totals=defaultdict(Counter)
    selected={}
    rows={}
    for line in roster.open():
        meeting=json.loads(line)
        for cut in meeting['cuts']:
            p=ROOT/cut['scored_files']
            ref=word_counts(p/'ref.json',cut['ref_sha256'])
            hyp=word_counts(p/'tcp_wer_hyp.json',cut['hyp_sha256'])
            a=cut['assignment']
            for n,counts in enumerate((ref,hyp)):
                keys=[pair[n] for pair in a if pair[n] is not None]
                assert len(keys)==len(counts) and set(keys)==set(counts)
            fixed=sum(max(0,hyp[y]-ref[x]) for x,y in a)
            any_pair=min_insertions(list(ref.values()), list(hyp.values()))
            cp=cut['cp']
            assert 0<=any_pair<=fixed<=cp['insertions']
            assert sum(ref.values())==cp['length']
            assert sum(hyp.values())-sum(ref.values())==cp['insertions']-cp['deletions']
            key=cut['cut']
            assert key not in rows
            out=dict(official_insertions=cp['insertions'], minimum_on_official_assignment=fixed,
                     minimum_under_any_assignment=any_pair, reference_words=sum(ref.values()),units=1)
            totals[meeting['dataset']].update(out)
            rows[key]=out
            if ('group-00002' in p.parts and meeting['dataset']=='ami-sdm') or ('group-00060' in p.parts and meeting['dataset']=='nsf'):
                selected[key]=dict(**out,reference_speaker_lengths=ref,hypothesis_speaker_lengths=hyp,
                                   assigned_speakers=a)
    assert len(rows)==270 and len(selected)==3
    assert [(totals[s]['units'],totals[s]['official_insertions']) for s in ('ami-sdm','nsf')]==[(110,2510),(160,11328)]
    return dict(source_sha256=sha(roster),controls=5,totals=totals,selected=selected,all_units=rows,
                interpretation='Length-forced lower bounds on the archived final word streams; no inference on the raw decoder stage or unique word identities.')


if __name__=='__main__':
    evidence=calculate()
    p=HERE/'length-bounds.json'
    temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(evidence,indent=1)+'\n')
    os.replace(temp,p)
    print(evidence['totals'])
    print([(k,v['official_insertions'],v['minimum_on_official_assignment'],v['minimum_under_any_assignment']) for k,v in evidence['selected'].items()])
