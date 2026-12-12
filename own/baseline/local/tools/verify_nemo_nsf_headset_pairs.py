"""Check which published speaker counts are attainable when both headset entries agree."""
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
evidence = base/'evidence/inputs'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def intervals(path, uid):
    rows = [line.split() for line in path.read_bytes().splitlines() if line.strip()]
    assert all(r[0]==b'SPEAKER' and r[1]==uid.encode() for r in rows)
    return [r[2:] for r in rows]


def integer_from_display(text, factor, n):
    printed = Decimal(text)
    unit = Decimal(1).scaleb(printed.as_tuple().exponent)
    integer = int(round(printed*n/factor))
    assert abs(Decimal(integer)*factor/n-printed)<=unit
    assert Decimal(factor)/n > 2*unit
    return integer


def compare():
    manifest = root/'data/nemotron-eval/mhm.json'
    groups = defaultdict(list)
    for r in json.loads(manifest.read_bytes()):
        assert r['condition']=='nsf-mhm'
        groups[Path(r['file'])].append(r)
    assert len(groups)==80 and all(len(pair)==2 for pair in groups.values())
    n = sum(map(len,groups.values()))
    card = root/'models/nemotron/README.md'
    assert sha(card)==json.loads((evidence/'nemo-paper-table1.json').read_bytes())['model_card_sha256']
    table = card.read_text().split('#### NOTSOFAR1 MHM\n',1)[1].split('####',1)[0]
    targets = {}
    for line in table.splitlines():
        if line.startswith('| `Nemotron-3-Diarization`'):
            _,seconds,_,_,der,sca,mae = [w.strip().replace('**','') for w in line.strip('|').split('|')]
            correct = integer_from_display(sca,100,n)
            errors = integer_from_display(mae,1,n)
            targets[seconds.split()[0]] = dict(published_DER=float(der),published_SCA=float(sca),published_MAE=float(mae),
                                               implied_correct=correct,implied_absolute_errors=errors,
                                               consistent_with_pairwise_equal_counts=correct%2==errors%2==0)
    assert len(targets)==4
    results = {}
    for seconds in targets:
        name = 'nemo-nsf-mhm-'+seconds
        folder = root/'outputs'/name
        native_path = evidence/(name+'-native-score.json')
        if not native_path.exists():
            continue
        score = json.loads((folder/'score.json').read_bytes())
        native = json.loads(native_path.read_bytes())
        assert native['native']['DER_percent']==score['DER_percent'] and native['recordings']==n
        audio = {Path(row['audio_filepath']).stem:row for row in map(json.loads,(folder/'audio.jsonl').read_bytes().splitlines())}
        pairs, hits, errors = [], 0, 0
        for src, pair in sorted(groups.items()):
            digest = sha(src)
            rows = []
            hyp_intervals = []
            for r in sorted(pair,key=lambda row:row['session']):
                uid = r['session']
                ref = Path(r['ref'])
                decoded = audio[uid]
                assert Path(decoded['audio_filepath']).samefile(src) and decoded['offset']==0
                assert Path(decoded['rttm_filepath'])==ref and decoded['duration']==r['frames']/16000
                assert digest==r['sha256'] and sha(ref)==r['reference_sha256']
                hyp = folder/'rttm'/(uid+'.rttm')
                spans = intervals(hyp,uid)
                hyp_intervals.append(spans)
                nr = len({s[5] for s in intervals(ref,uid)})
                nh = len({s[5] for s in spans})
                hits += nr==nh
                errors += abs(nr-nh)
                rows.append(dict(session=uid,reference=nr,prediction=nh,hypothesis_sha256=sha(hyp)))
            assert rows[0]['reference']==rows[1]['reference']
            pairs.append(dict(meeting=src.stem,audio_sha256=digest,rows=rows,
                              same_prediction_count=rows[0]['prediction']==rows[1]['prediction'],
                              identical_hypothesis_intervals=hyp_intervals[0]==hyp_intervals[1]))
        assert len(audio)==sum(len(p['rows']) for p in pairs)==n
        assert score['SCA_percent']==100*hits/n and score['speaker_count_MAE']==errors/n
        same = sum(p['same_prediction_count'] for p in pairs)
        if same==len(groups):
            assert hits%2==errors%2==0
        results[seconds] = dict(official_score=score,correct=hits,absolute_errors=errors,
                                equal_count_pairs=same,
                                identical_interval_pairs=sum(p['identical_hypothesis_intervals'] for p in pairs),pairs=pairs)
    report = dict(population=n,meetings=len(groups),manifest_sha256=sha(manifest),model_card_sha256=sha(card),
                  targets=targets,runs=results)
    (evidence/'nemo-nsf-headset-pair-counts.json').write_text(json.dumps(report,indent=2)+'\n')
    return report


if __name__=='__main__':
    result = compare()
    for delay,target in result['targets'].items():
        observed = result['runs'].get(delay,{})
        print(delay,target,observed.get('correct'),observed.get('equal_count_pairs'))
