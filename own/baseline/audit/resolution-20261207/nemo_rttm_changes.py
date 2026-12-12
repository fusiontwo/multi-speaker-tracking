"""Compare complete RTTM timelines after a single optimal speaker renaming per recording."""
from collections import Counter, defaultdict
from decimal import Decimal
from functools import lru_cache
import hashlib
import json
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]


def micros(text):
    return int((Decimal(str(text))*1_000_000).to_integral_value())


def events(path, start, end):
    changes = defaultdict(Counter)
    for line in path.read_text().splitlines():
        fields = line.split()
        t = micros(fields[3])
        l,r = max(start,t), min(end,t+micros(fields[4]))
        if l < r:
            changes[l][fields[7]] += 1
            changes[r][fields[7]] -= 1
    return changes


def correspondence(a_labels,b_labels,overlap):
    # A row may map to an unused slot when the two hypotheses have different speaker counts.
    labels = tuple(sorted(b_labels))+tuple(None for _ in range(max(0,len(a_labels)-len(b_labels))))
    @lru_cache(None)
    def best(i,mask):
        if i == len(a_labels):
            return 0,()
        candidates = []
        for j,b in enumerate(labels):
            if mask & (1<<j):
                continue
            tail,indices = best(i+1,mask | (1<<j))
            candidates.append((tail+overlap[a_labels[i],b],(j,)+indices))
        return max(candidates)
    _, seq = best(0,0)
    return {a_labels[i]:labels[j] for i,j in enumerate(seq)}


def compare(paths,span):
    changes = [events(p,*span) for p in paths]
    grid = sorted({*span,*changes[0],*changes[1]})
    active = [Counter(),Counter()]
    timeline = []
    weight = Counter()
    for l,r in zip(grid,grid[1:]):
        for counts,delta in zip(active,changes,strict=True):
            counts.update(delta.get(l,{}))
        a,b = (tuple(sorted(s for s,n in counts.items() if n>0)) for counts in active)
        for x in a:
            for y in b:
                weight[x,y] += r-l
        timeline.append((l,r,a,b))
    names = [sorted(counts) for counts in active]
    mapping = correspondence(*names,weight)
    seconds = Counter()
    first = None
    for l,r,a,b in timeline:
        mapped = {mapping[x] for x in a}
        shared = len(mapped.intersection(b))
        if set(a)!=set(b):
            seconds["named_activity_diff"] += r-l
        if max(len(a),len(b))>shared:
            if first is None:
                first = dict(start_us=l,end_us=r,a=a,b=b)
            seconds["partition_diff"] += r-l
            seconds["only_a_speaker_time"] += (len(a)-shared)*(r-l)
            seconds["only_b_speaker_time"] += (len(b)-shared)*(r-l)
            seconds["count_diff"] += (r-l)*(len(a)!=len(b))
    return dict(sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths],
        global_mapping=mapping, first_partition_diff=first,
        duration_us={key:seconds[key] for key in ('partition_diff','count_diff','named_activity_diff',
                                                 'only_a_speaker_time','only_b_speaker_time')})


def main():
    dirs = dict(native_a=root/'.artifacts/outputs/nemo-official-cu13-sdm-0.32',
                native_b=root/'.artifacts/outputs/nemo-official-cu12-sdm-0.32',
                controlled_a=here/'nemo-full/A',controlled_b=here/'nemo-full/B')
    manifest = [json.loads(l) for l in (dirs['native_a']/'audio.jsonl').read_text().splitlines()]
    output = {}
    for a,b in [('native_a','native_b'),('native_a','controlled_a'),('native_b','controlled_b'),
                ('controlled_a','controlled_b')]:
        rows = {}
        for row in manifest:
            uid = Path(row['audio_filepath']).stem
            start = micros(row['offset'])
            rows[uid] = compare([dirs[s]/'rttm'/(uid+'.rttm') for s in (a,b)],
                                (start,start+micros(row['duration'])))
        assert len(rows)==16
        output[a+'/'+b] = dict(meetings=rows,
            identical_partition=sum(r['duration_us']['partition_diff']==0 for r in rows.values()),
            partition_diff_seconds=sum(r['duration_us']['partition_diff'] for r in rows.values())/1e6)
    dest = here/'nemo-full-rttm.json'
    temp = dest.with_suffix('.pending')
    temp.write_text(json.dumps(output,indent=1)+'\n')
    temp.replace(dest)


if __name__ == '__main__':
    main()
