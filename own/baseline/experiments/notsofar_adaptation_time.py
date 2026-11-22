"""Measure five-epoch adaptation costs on original devices and count the full synthesis workload when ready."""
import argparse
import json
from pathlib import Path

from evaluation.io import digest
from scripts.serial_experiments import save


ROOT=Path('results/metrics/notsofar_device_adaptation')


def read(path):
    return json.loads(path.read_text())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--full',action='store_true')
    full=parser.parse_args().full
    observed=[];sources={}
    for split,cohort in [('dev','scores'),('test','scores_first_pair')]:
        aggregate=ROOT/split/cohort/'KD.json'
        ledger=read(aggregate);sources[str(aggregate)]=digest(aggregate)
        for key,sha in ledger['receipts'].items():
            folder=ROOT/split/key/'adapted'
            receipt=folder/'complete.json';d=read(receipt)
            if digest(receipt)!=sha:raise ValueError('Changed adaptation receipt')
            epochs=folder/'training_epochs.json'
            if digest(epochs)!=d['files'][epochs.name]:raise ValueError('Changed training history')
            rows=read(epochs)
            if len(rows)!=5 or any(r['examples']!=d['windows'] for r in rows):
                raise ValueError('Expected five complete passes per device')
            seconds=sum(r['seconds'] for r in rows)
            if abs(d['training_seconds']-seconds)>1e-7:raise ValueError('Different trainer clock')
            observed.append(dict(split=split,device=key,windows=d['windows'],examples=5*d['windows'],seconds=seconds,
                epochs_file=str(epochs),epochs_sha256=digest(epochs),peak_cuda_bytes=d['peak_gpu_bytes']))
    shared=dict(observations=observed,native_receipts=sources,code_sha256=digest(__file__),
        scope='Five complete adaptation epochs on each original device with a locally trained teacher. Timings cover optimizer loops, '
              'excluding spatial inference, source rendering, Kaldi enrollment, new recognition, scoring and queue waits. '
              'The two original test devices are repeated observations of one meeting.')
    if not full:
        save(ROOT/'measured_device_training_time.json',shared);return
    inventory=ROOT/'test/scores/synthesis.json'
    plan=read(inventory)
    if len(plan['rows'])!=160 or plan['meetings']!=80:raise ValueError('Incomplete native synthesis roster')
    seen={row['device'] for row in observed if row['split']=='test'}
    remaining=0;devices=0
    for r in plan['rows']:
        key=r['session']+'/'+r['device']
        rec=ROOT/'test'/key/'synthesis/complete.json'
        if (digest(rec)!=plan['receipts'][key] or read(rec)['eligible_windows']!=r['eligible_windows']):
            raise ValueError('Unverified expected window count')
        if key not in seen:
            remaining+=5*r['eligible_windows'];devices+=int(r['eligible_windows']>0)
    rate=sum(r['seconds'] for r in observed)/sum(r['examples'] for r in observed)
    save(ROOT/'test/scores/training_cost.json',dict(**shared,devices_with_remaining_work=devices,
        remaining_examples=remaining,projected_training_loop_s=remaining*rate,inventory_sha256=digest(inventory),
        estimate_scope='All recorded development and first test pair visits pooled for throughput. Full target-device window counts measured after rendering.'))


if __name__=='__main__':
    main()
