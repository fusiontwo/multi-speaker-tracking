"""Reproduce fixed seeds 2027--2030; retain the already measured seed 2026.

The original ten-case run commands were saved before execution. This entry
point reproduces them exactly and rejects mismatching completed artifacts.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time


def command(case,folder):
    return ['.venv-gpu/bin/python','-m','baselines.arraydps.run','--dataset','libricss',
        '--session',case['session'],'--recording','array','--start',str(case['start']),
        '--duration',str(case['duration']),'--channels','0','1','2','--speakers','2',
        '--speaker-count-source','oracle','--recipe','official_code','--start-trial','1',
        '--trials','4','--output',str(folder)]


def main():
    p=argparse.ArgumentParser();p.add_argument('--verify-only',action='store_true');a=p.parse_args()
    root=Path('results/metrics/arraydps_five_trials');root.mkdir(parents=True,exist_ok=True)
    cases=json.loads(Path('configs/arraydps_overlap_candidates.json').read_text())
    protocol=dict(recipe='official_code',steps=400,trial_indices=list(range(5)),seeds=list(range(2026,2031)),
        first_trial_reused='results/metrics/arraydps_overlap_v2',
        selection='maximum reference-channel mixture reconstruction SNR using original FCP calc_snr; no GT in selection',
        early_stop=False,cases=cases)
    if (root/'protocol.json').exists():
        if json.loads((root/'protocol.json').read_text())!=protocol:raise ValueError('Frozen protocol differs')
    elif a.verify_only:raise FileNotFoundError('Frozen protocol unavailable')
    else:(root/'protocol.json').write_text(json.dumps(protocol,indent=2))
    events=[]
    for i,case in enumerate(cases):
        folder=root/f'case_{i:02d}';cmd=command(case,folder)
        if (folder/'run.json').exists():
            old=json.loads((folder/'run.json').read_text())
            assert old['recipe']=='official_code' and old['trials']==4 and old['trial_start']==1 and old['steps']==400
            assert [x['seed'] for x in old['measurements']]==[2027,2028,2029,2030]
            assert json.loads((folder/'input_case.json').read_text())==case
            assert json.loads((folder/'command.json').read_text())==cmd
            continue
        if a.verify_only:raise FileNotFoundError('Incomplete case '+str(i))
        folder.mkdir(parents=True,exist_ok=True)
        (folder/'command.json').write_text(json.dumps(cmd,indent=2))
        (folder/'input_case.json').write_text(json.dumps(case,indent=2))
        before=time.perf_counter()
        with (folder/'execution.log').open('w') as log:
            r=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT)
        events.append(dict(case=i,returncode=r.returncode,seconds=time.perf_counter()-before))
        (root/'reproduction_execution.json').write_text(json.dumps(events,indent=2))
        if r.returncode:raise RuntimeError('Sampling failed: inspect '+str(folder/'execution.log'))
    print(json.dumps(dict(verified_completed_cases=len(cases),new_cases_executed=len(events))))


if __name__=='__main__':main()
