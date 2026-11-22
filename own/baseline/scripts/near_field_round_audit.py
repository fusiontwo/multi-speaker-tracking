"""Verify completed synthesized rooms against their native schedules before reporting waveform hours."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import time

from evaluation.io import digest
from scripts.notsofar_nf_schedule import ROOT,RATE
from scripts.serial_experiments import save

OUT=Path('results/metrics/mca_near_field')


def main():
    args=argparse.ArgumentParser();args.add_argument('round',type=int);args.add_argument('--wait',action='store_true');a=args.parse_args()
    if a.round<0:raise ValueError('Round index must be nonnegative')
    plan=ROOT/'rounds'/f'{a.round:04d}.json.gz';schedules=json.loads(gzip.decompress(plan.read_bytes()));sha=digest(plan)
    source={v['utterance_id']:v['speaker_id'] for v in json.loads((ROOT/'catalog.json').read_text())['sources']}
    checked={};counts=Counter();samples=0;seconds=0.
    parent=OUT/'rounds'/f'{a.round:04d}'
    for i,expected in enumerate(schedules):
        p=parent/f'{i:04d}.json'
        while a.wait and not p.is_file():time.sleep(10)
        v=json.loads(p.read_text())
        speakers=sorted({source[uid] for uid,offset in expected['inputs']})
        if (v['schedule_sha256'],v['samples'],v['inputs'],v['speakers'])!=(sha,expected['samples'],expected['inputs'],speakers):
            raise ValueError('Waveform receipt differs from the registered source schedule')
        keys={'mixture.wav',*[f'mixture_early_image{s}.wav' for s in speakers]}
        if set(v['waveform_sha256'])!=keys or set(v['peak_pcm'])!=keys or not all(len(h)==64 for h in v['waveform_sha256'].values()):
            raise ValueError('Incomplete mixture or speaker images')
        counts[len(speakers)]+=1;samples+=v['samples'];seconds+=v['wall_s'];checked[p.name]=digest(p)
    save(OUT/f'round_{a.round:04d}.json',dict(rooms=len(checked),samples=samples,hours=samples/(RATE*3600),
        stage_wall_s=seconds,room_speaker_count=counts,receipts=checked,schedule_sha256=sha,
        scope='Only native waveform outputs with complete mixture and individual early-image hashes. Source duration counts each simulated room once across microphones. Training or separation quality is not inferred.'))


if __name__=='__main__':
    main()
