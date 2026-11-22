"""Collect protocol-specific operation counts, with explicit missing/unmatched costs."""
from pathlib import Path
import csv
import json
import numpy as np
from evaluation.io import digest

ROOT=Path('results/metrics/native_compute')


def main():
    rows=[]
    files={}
    for p in sorted(ROOT.glob('*_cpu.json'))+sorted(ROOT.glob('*_cuda.json')):
        r=json.loads(p.read_text())
        files[str(p)]=digest(p)
        if p.stem=='arraydps_cuda':
            repeat=ROOT/'arraydps_repeatability.json'
            files[str(repeat)]=digest(repeat)
            note=' Under the same seed, independent uninstrumented runs differed even after source-permutation and gain matching. Operation counts describe the traced run and wall time describes the separately identified native run.'
            rows.append(dict(component=r['component'],device='cuda',method='PyTorch registered forward/backward formulas',
                input='Complete LOCATA two-source recording, 4 channels, one 400-step trial',GFLOPs=r['registered_FLOPs']/1e9,
                measured_RTF=r['uninstrumented_RTF'],peak_GPU_MiB=r['uninstrumented_peak_GPU_bytes']/2**20,
                uncounted_op_types=len(r['ops_outside_registry']),scope=r['scope']+note))
            continue
        if r['covered_FLOPs']!=sum(r['per_op_FLOPs'].values()):raise ValueError('Incomplete operations ledger')
        rows.append(dict(component=r['component'],device=r['device'],method='PyTorch registered forward formulas',
            input=f"{r['input_audio_s']:g} s input",GFLOPs=r['covered_FLOPs']/1e9,measured_RTF=r['median_RTF'],
            peak_GPU_MiB=None if r['peak_cuda_allocated_bytes'] is None else r['peak_cuda_allocated_bytes']/2**20,
            uncounted_op_types=len(r['observed_ops_outside_registry']),scope=r['inputs']['scope']))
    p=ROOT/'phasecoder_xla.json';r=json.loads(p.read_text());files[str(p)]=digest(p)
    costs=r['compiled_cost'];g=costs['flops'] if isinstance(costs,dict) else sum(x.get('flops',0) for x in costs)
    rows.append(dict(component='PhaseCoder',device=r['backend'],method='XLA compiled cost estimate',
        input='250 ms, four physical microphones',GFLOPs=g/1e9,measured_RTF=r['median_RTF'],
        peak_GPU_MiB=None,uncounted_op_types=None,scope=r['scope']))
    rows.append(dict(component='RAISE full agent',device=None,method=None,input=None,GFLOPs=None,measured_RTF=None,
        peak_GPU_MiB=None,uncounted_op_types=None,scope='The routed paid service and complete multimodel path have no audited total. DIRECT-only benchmark timings are separate.'))
    dest=Path('results/tables/native_model_operation_counts.csv')
    with dest.open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    summary=dict(entries=len(rows),evidence=files,table=str(dest),table_sha256=digest(dest),
        scope='Different tasks and input lengths. Multiply/add convention follows the counting backend. These are registered or compiled operator costs for each listed path; they cannot establish complete action FLOPs for end-to-end schedule comparisons.')
    (ROOT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(dest,len(rows),'conditions')


if __name__=='__main__':main()
