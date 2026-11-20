"""Run the unchanged ten-source probe after a user changes USB topology.

Device indices in this run are defined by its own saved USB paths. Moving the
whole hub preserves relative order; moving individual speakers requires a new
physical mapping and must not silently inherit old speaker-angle labels.
"""
import argparse
import json
import re

import numpy as np

from hardware_validation import R, discover, dump, run_group, snapshot


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--label',required=True)
    p.add_argument('--mapping-from',help='Previous devices JSON; preserve IDs when exactly one USB path is moved')
    a=p.parse_args()
    if not re.fullmatch(r'[a-zA-Z0-9_]+',a.label):
        p.error('label must contain only letters, digits and underscores')
    target=R/f'results/hardware/{a.label}.json'
    if target.exists():
        raise RuntimeError('Refusing to overwrite previous run')
    sinks=discover()
    if len(sinks)!=10:
        raise RuntimeError(f'Expected 10 speakers, found {len(sinks)}')
    if a.mapping_from:
        previous=json.loads(__import__('pathlib').Path(a.mapping_from).read_text())
        by_path={s['properties']['device.bus_path']:s for s in sinks}
        ordered=[by_path.get(s['properties']['device.bus_path']) for s in previous]
        unknown=[s for s in sinks if s['properties']['device.bus_path'] not in
                 {p['properties']['device.bus_path'] for p in previous}]
        missing=[i for i,s in enumerate(ordered) if s is None]
        if len(missing)!=1 or len(unknown)!=1:
            raise RuntimeError(f'One-device rewire mapping requires exactly one removed/new path; got {len(missing)}/{len(unknown)}')
        ordered[missing[0]]=unknown[0]
        sinks=ordered
        dump(R/f'results/audit/{a.label}_mapping_change.json',dict(previous=a.mapping_from,
             moved_index=missing[0],old_path=previous[missing[0]]['properties']['device.bus_path'],
             new_path=unknown[0]['properties']['device.bus_path'],
             basis='Nine unchanged USB paths plus user-reported movement of one cabinet; identical serial numbers cannot independently identify it.'))
    dump(R/f'results/audit/{a.label}_environment.json',snapshot())
    dump(R/f'results/audit/{a.label}_devices.json',sinks)
    cfg=np.load(R/'data/calibration/templates.npz')
    result=run_group(a.label,list(range(10)),sinks,cfg['probes'],cfg['frequencies'])
    decisions=[]
    for r in result['rows']:
        # Unchanged absolute SNR gate; relative-level comparison requires
        # confirmed cabinet mapping after a physical rewire.
        tones=all(t['snr_db']>10 for t in r['tones'])
        decisions.append(dict(device=r['device'],code_and_timing=r['code_valid'],all_tone_snr_gt_10db=tones,
                              relative_level_check='pending confirmed cabinet mapping'))
    dump(R/f'results/hardware/{a.label}_decisions.json',dict(rows=decisions,
         ten_source_candidate=all(d['code_and_timing'] and d['all_tone_snr_gt_10db'] for d in decisions),
         limitations='A short probe does not establish speech routing or long-duration stability. Physical cabinet identity must be checked after rewiring.'))
    print(json.dumps(decisions,indent=2))


if __name__=='__main__':
    main()
