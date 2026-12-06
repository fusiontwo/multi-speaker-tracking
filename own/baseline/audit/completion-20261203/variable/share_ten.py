"""Advance the registered ten-channel worker while the other CPU pair evaluates nine."""
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import fp32_b_ram as evaluator

MERGED = Path('/tmp/fp32-b-merged')
SUBSET = '10ch_unmatch'


class Handoff(Exception):
    pass


def other_worker_nearly_ready():
    return len(list((MERGED/'9ch_unmatch').glob('*.json'))) >= 480


def publish(dest, record):
    evaluator.put_original(dest,record)
    enhanced = dest.with_suffix('.npy')
    target = MERGED/SUBSET
    mounted = MERGED.parent/'fp32-b-stage'
    source = mounted/'ten-share'/SUBSET
    destination = mounted/'waves'/SUBSET
    try:
        os.link(source/enhanced.name,destination/enhanced.name)
    except FileExistsError:
        assert enhanced.read_bytes() == (target/enhanced.name).read_bytes()
    try:
        os.link(mounted/'ten-share'/SUBSET/dest.name,mounted/'waves'/SUBSET/dest.name)
    except FileExistsError:
        previous = json.loads((target/dest.name).read_bytes())
        assert all(previous[k] == v for k,v in record.items() if k != 'seconds')
    if other_worker_nearly_ready() or subprocess.run(
        ['systemctl','--user','is-active','--quiet','spatex-variable-ram-b-1203']).returncode:
        raise Handoff


if __name__ == '__main__':
    evaluator.put_original = evaluator.put
    evaluator.put = publish
    if not other_worker_nearly_ready():
        try:
            evaluator.run(SUBSET,False)
        except Handoff:
            pass
