"""Report completed rows and a wall-clock ETA from the two remaining serial worker queues."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import statistics
import os
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from score import MICS, SETS


def status():
    shards, rates, times = {}, {}, {}
    for subset in SETS:
        times[subset] = []
        for parity in (0,1):
            path = HERE/'rows'/('%s-%d.jsonl' % (subset,parity))
            raw = path.read_bytes().splitlines(keepends=True) if path.exists() else []
            rows = [json.loads(line) for line in raw if line.endswith(b'\n')]
            assert len({r['id'] for r in rows}) == len(rows) <= 250
            durations = [r['seconds'] for r in rows if r.get('prediction_origin','fresh_cpu')=='fresh_cpu']
            shards[subset,parity] = len(rows)
            times[subset].extend(durations[-30:])
        if times[subset]:
            rates[subset] = statistics.median(times[subset])
    base = next((s for s in ('9ch_unmatch','10ch_unmatch','1_4ch_fixed') if s in rates), None)
    estimated = {s:rates.get(s,rates[base]*MICS[s]/MICS[base]) if base else 0 for s in SETS}
    left = [sum((250-shards[s,p]) * estimated[s] for s in SETS) for p in (0,1)]
    now = datetime.now(timezone(timedelta(hours=9)))
    return dict(observed_at=now.isoformat(timespec='seconds'), complete=sum(shards.values()), expected=1500,
                counts={s:shards[s,0]+shards[s,1] for s in SETS},
                fresh_scene_median_seconds=rates, fresh_timing_sample_counts={s:len(t) for s,t in times.items()},
                remaining_worker_hours=[round(x/3600,2) for x in left],
                projected_completion=(now+timedelta(seconds=max(left))).isoformat(timespec='minutes') if base else None,
                method='Maximum remaining serial worker time; median of last 30 fresh scenes per subset and shard. Missing subset timing estimated linearly from nine mics. Excludes retained WAV scoring. Shared-host projection.')


if __name__=='__main__':
    result=status()
    tmp=HERE/('progress.%d.tmp' % os.getpid())
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(HERE/'progress.json')
    print(json.dumps(result))
