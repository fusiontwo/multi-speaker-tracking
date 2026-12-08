"""Project the local renderer cost from completed original RIR shards."""
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/'.artifacts/outputs/phasecoder-1p5m-retrain-20261202'


def main():
    log = (OUT/'rirgen.log').read_bytes()
    journal = (OUT/'ring-shards.jsonl').read_bytes()
    records = {r['shard']: r for r in map(json.loads, journal.splitlines())}
    timings = {}
    workers = None
    for line in log.decode().splitlines():
        start = re.match(r'^start .* workers=(\d+) pid=', line)
        if start:
            workers = int(start[1])
        row = re.match(r'^shard (\d+) ([\d.]+)s ([\d.]+)MB ', line)
        if row:
            shard = int(row[1])
            assert workers == 3 and shard not in timings
            timings[shard] = (float(row[2]), float(row[3]))
    assert set(timings) == set(records) == set(range(len(records)))
    assert len({r['sha256'] for r in records.values()}) == len(records)
    total = sum(r['rirs'] for r in records.values())
    seconds = sum(t[0] for t in timings.values())
    megabytes = sum(t[1] for t in timings.values())
    ratio = 1_500_000 / total
    result = dict(shards=len(records), distinct_source_rirs=total, workers=3,
                  rooms=sum(r['rooms'] for r in records.values()),
                  order_capped_rooms=sum(r['order_capped'] for r in records.values()),
                  generation_elapsed_s=round(seconds, 1), written_MB_rounded=round(megabytes, 1),
                  projected_generation_hours=seconds*ratio/3600,
                  projected_full_archive_GB=megabytes*ratio/1000,
                  inputs_sha256={name: hashlib.sha256(raw).hexdigest()
                                 for name,raw in [('rirgen.log', log), ('ring-shards.jsonl', journal)]})
    (HERE/'phase-rir-cost.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
