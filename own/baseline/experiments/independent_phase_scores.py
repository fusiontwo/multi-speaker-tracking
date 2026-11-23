"""Decode archived RSL bins with the frozen calibration, and physical distance on new runs."""
import csv
import gzip
import json
from math import fsum
from pathlib import Path
from evaluation.io import digest
from experiments.independent_paths import AUDIT

def az_error(angle,truth):
    return abs((angle-truth+180)%360-180)

def main():
    root=AUDIT/'phasecoder'
    detail=json.loads((root/'results.json').read_text())
    rsl=Path('results/metrics/phasecoder_rsl_test/colab_whole/active_frames.csv.gz')
    stats={}
    with gzip.open(rsl,'rt') as f:
        for row in csv.DictReader(f):
            profile=row['profile'];out=stats.setdefault(profile,dict(frames=0,finite=0,signed=0,notebook=0,recordings=set()))
            k=int(row['azimuth_bin']);gt=float(row['source_azimuth_deg'])
            out['frames']+=1;out['recordings'].add(row['recording'])
            if k==37:continue
            out['finite']+=1;out['signed']+=az_error(-180+10*k,gt)<=10
            correct=az_error(k*360/37,gt)<=10
            assert correct==(row['correct_at_10']=='True')
            out['notebook']+=correct
    for row in stats.values():row['recordings']=len(row['recordings'])
    distance=[]
    for mode in ['rows','frame_major']:
        for group in ['synthetic','data_external']:
            rows=[r for r in detail[mode] if r['group'].startswith(group)]
            found=[r for r in rows if r['distance_bin']!=12]
            errors=[abs(.1+r['distance_bin']*(6.-.1)/12-r['known'][2]) for r in found]
            distance.append(dict(mode=mode,group=group,frames=len(rows),finite=len(found),conditional_MAE_m=fsum(errors)/len(found) if found else None))
    (root/'physical_tasks.json').write_text(json.dumps(dict(rsl=stats,rsl_ledger_sha256=digest(rsl),
        distance=distance,distance_convention='Public notebook display centres, final class treated as no-source per README. Conditional error excludes abstentions.',
        result_sha256=digest(root/'results.json')),indent=2))
if __name__=='__main__':main()
