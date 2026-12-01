#!/usr/bin/env python3
"""Compare auditor re-scores with the model card (parsed here from the HF README) and with master_evaluation.csv."""
import csv
import json
import re
import sys
from pathlib import Path

base = Path('/home/yereum/proj/multi-speaker/own/baseline')
readme = Path('/home/yereum/speech-official-XyMSS1/models/nemotron/README.md').read_text()
rescored = {Path(o['run']).name: o for o in json.loads(Path(sys.argv[1]).read_text())}

# --- parse the card's per-dataset tables (Nemotron-3-Diarization rows only)
card = {}
section = None
for line in readme.splitlines():
    m = re.match(r'^#### (.+)$', line.strip())
    if m:
        section = m.group(1).strip()
        continue
    if section and line.startswith('| `Nemotron-3-Diarization`'):
        cells = [c.strip().strip('*') for c in line.strip().strip('|').split('|')]
        lat = cells[1].replace(' s', '')
        try:
            nums = [float(c) for c in cells[2:]]
        except ValueError:
            continue  # throughput tables
        card[(section, lat)] = nums
sections = {'ihm': 'AMI Test MHM', 'sdm': 'AMI Test SDM', 'ali-far': 'AliMeeting Test Far', 'ali-near': 'AliMeeting Test Near',
            'nsf-sc': 'NOTSOFAR1 SC', 'nsf-mhm': 'NOTSOFAR1 MHM'}

rows = list(csv.DictReader((base / 'master_evaluation.csv').open()))
me = {}
for r in rows:
    if r['model'] == 'nemotron':
        me[(r['dataset'], r['evaluation_condition'].split()[0], r['metric'])] = r

TOL = {'DER_percent': 0.10, 'SCA_percent': 0.10, 'speaker_count_MAE': 0.01}
report = []
for ch, sec in sections.items():
    for lat in ('30.4', '1.04', '0.64', '0.32'):
        nums = card.get((sec, lat))
        if nums is None:
            continue
        if ch.startswith('nsf'):
            pub = dict(DER_percent=nums[2], SCA_percent=nums[3], speaker_count_MAE=nums[4])
        else:
            pub = dict(DER_percent=nums[0], SCA_percent=nums[1], speaker_count_MAE=nums[2])
        entry = dict(channel=ch, dataset=sec, latency=lat, published=pub, stacks={})
        for stack in ('cu13', 'cu12'):
            o = rescored.get(f'nemo-official-{stack}-{ch}-{lat}')
            if o is None:
                entry['stacks'][stack] = None
                continue
            vals = {k: o[k] for k in TOL}
            inside = {k: abs(vals[k] - pub[k]) <= TOL[k] + 1e-12 for k in TOL}
            entry['stacks'][stack] = dict(values=vals, inside=inside, all_inside=all(inside.values()), n=o['recordings'])
        # master_evaluation values
        mrow = {}
        for k in TOL:
            r = me.get((sec, lat, k))
            if r:
                mrow[k] = dict(published=r['published_score'], a=r['environment_a_score'], b=r['environment_b_score'],
                               ta=r['within_tolerance_a'], tb=r['within_tolerance_b'], status=r['status'])
        entry['master'] = mrow
        a, b = entry['stacks']['cu13'], entry['stacks']['cu12']
        entry['auditor_strict_numbers'] = bool(a and b and a['all_inside'] and b['all_inside'])
        # consistency with master_evaluation
        mism = []
        for k in TOL:
            m = mrow.get(k)
            if not m:
                mism.append(f'{k}: no master row')
                continue
            if abs(float(m['published']) - pub[k]) > 1e-9:
                mism.append(f'{k}: published {m["published"]} vs card {pub[k]}')
            for stack, col in (('cu13', 'a'), ('cu12', 'b')):
                st = entry['stacks'][stack]
                if st is None:
                    if m[col]:
                        mism.append(f'{k}: master {col}={m[col]} but no {stack} run')
                    continue
                if not m[col]:
                    mism.append(f'{k}: master {col} empty but {stack} run exists')
                elif abs(float(m[col]) - st['values'][k]) > 1e-9:
                    mism.append(f'{k}: master {col}={m[col]} vs rescored {st["values"][k]}')
        entry['master_mismatches'] = mism
        report.append(entry)

Path(sys.argv[2]).write_text(json.dumps(report, indent=1) + '\n')
for e in report:
    a, b = e['stacks']['cu13'], e['stacks']['cu12']
    fmt = lambda s: 'none' if s is None else ' '.join(f"{s['values'][k]:.4f}{'' if s['inside'][k] else '!'}" for k in TOL)
    status = {m['status'] for m in e['master'].values()}
    print(f"{e['dataset']:22s} {e['latency']:5s} card={e['published']['DER_percent']:.2f}/{e['published']['SCA_percent']:.2f}/"
          f"{e['published']['speaker_count_MAE']:.4f} cu13=[{fmt(a)}] cu12=[{fmt(b)}] auditor_both_inside={e['auditor_strict_numbers']} "
          f"master_status={','.join(sorted(status))} mismatches={e['master_mismatches']}")
