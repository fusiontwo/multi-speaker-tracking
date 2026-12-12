"""Attribute observed wall time to training, inference, scoring and checkpoint writes."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import account as a

def durations(data):
    d=a.D
    items=defaultdict(lambda:defaultdict(float))
    def add(job,k,v):
        if v is not None:items[job][k]+=max(0.,v)
    timing=a.lines(d/'spx-timing.jsonl')
    for r in timing:
        period=r['end']-r['start'];kind=r['kind']
        if kind=='evaluation':
            infer=r['cuda_forward_seconds']
            add('spx6','inference',infer)
            add('spx6','evaluation',period-infer)
        elif kind in ('initialization','checkpoint'):add('spx6',kind,period)
    rows=a.lines(d/'processes.jsonl')
    starts={r['args'][3]:r['at'] for r in rows if r['kind']=='process-start' and r['job']=='spx6' and len(r['args'])>=6 and r['args'][4]=='four' and r['args'][2].endswith('matched.py')}
    admitted=data['resources']['spx6']['intervals']
    if admitted:starts.setdefault('single',admitted[0]['begin'])
    for arm,stages in data['spatex']['arms'].items():
        for stage,c in stages.items():
            add('spx6','training',c['train_seconds'])
            p=a.M/arm/stage
            if stage=='four' and arm in starts:
                last=a.get(p/'progress.json')
                write=last['update_with_commit_seconds']-last['train_seconds']
                committed=(p/'checkpoint.pt').stat().st_mtime
                active=c['active_seconds']+write
                add('spx6','initialization',committed-active-starts[arm])
                add('spx6','checkpoint',active-c['train_seconds'])
                evalfile=p/f"eval-{last['stage_step']}.json"
                if evalfile.exists():add('spx6','inference_evaluation_combined',evalfile.stat().st_mtime-committed)
    for p in (d/'spx-dev').glob('*/*/*.json'):
        r=a.get(p);es=r['evaluation_seconds']
        # After row-level restart, use per-row times only once, for the earliest committed copy.
        total=sum(v.get('seconds',0) for v in r['rows'])
        if all('inference_seconds' in v for row in r['rows'] for v in row['outputs']):
            inf=sum(v['inference_seconds'] for row in r['rows'] for v in row['outputs'])
            add('fixed-shared-objective','inference',inf)
            add('fixed-shared-objective','evaluation',total-inf)
        else:add('fixed-shared-objective','inference_evaluation_combined',total or es)
    for folder in (d/'spx-dev').glob('*/*/*-rows'):
        if folder.with_name(folder.name.removesuffix('-rows')+'.json').exists():continue
        for page in folder.glob('*.json'):
            row=a.get(page)
            if 'seconds' not in row:continue
            inf=sum(x.get('inference_seconds',0) for x in row['outputs'])
            if inf:
                add('fixed-shared-objective','inference',inf)
                add('fixed-shared-objective','evaluation',row['seconds']-inf)
            else:add('fixed-shared-objective','inference_evaluation_combined',row['seconds'])
    for arm,v in data['diversity'].items():
        add('spx6','training',v['train_seconds'])
        add('spx6','rendering',v['renderer_seconds'])
        for e in a.lines(a.Path(v['folder'])/'timing.jsonl'):
            k=e['kind']
            add('spx6',k if k in ('initialization','checkpoint') else 'inference_evaluation_combined',e['end']-e['start'])
    phase=data['phase']
    for arm,v in phase['branches'].items():
        worker='pfix6' if arm in ('low_lr','rehearse','rehearse_low_lr') else 'phase6'
        add(worker,'training',v['train_seconds'])
        add(worker,'training_diagnostics',v['inference_seconds'])
        if v['endpoint']:add(worker,'inference_evaluation_combined',v['endpoint']['evaluation_seconds'])
    for e in phase['timing']:
        k=e['event']
        add(e.get('worker','phase6'),k if k in ('initialization','checkpoint') else 'inference_evaluation_combined',e['end']-e['start'])
    deform=phase['geometry_curriculum']['cursor']
    if deform:
        add('pfix6','training',deform['train_seconds'])
        for e in a.lines(d/'phase/geometry-curriculum/timing.jsonl'):
            add('pfix6',e['kind'] if e['kind']!='development' else 'inference_evaluation_combined',e['end']-e['start'])
    more=phase['matched_exposure']['cursor']
    if more:
        add('pgate6','training',more['train_seconds'])
        for e in a.lines(d/'phase/matched-transfer-24k/timing.jsonl'):
            add('pgate6',e['event'] if e['event'] in ('checkpoint','initialization') else 'inference_evaluation_combined',e['end']-e['start'])
    for arm,v in phase['gate4'].items():
        worker='prot6' if arm.startswith('repeat-acoustic') else 'pgate6'
        add(worker,'training',v['cursor']['training_seconds'])
        for e in a.lines(d/'phase/registered-gate4'/arm/'timing.jsonl'):
            add(worker,e['kind'] if e['kind'] in ('checkpoint','initialization') else 'inference_evaluation_combined',e['end']-e['start'])
    for arm,v in phase['transition_controls'].items():
        add('prot6','training',v['cursor']['training_seconds'])
        for e in a.lines(d/'phase/transition-controls'/arm/'timing.jsonl'):
            kind=e['kind']
            add('prot6',kind if kind in ('initialization','checkpoint') else 'inference_evaluation_combined',e['end']-e['start'])
    for v in phase['paired_geometry'].values():add('prot6','training',v['cursor']['train_seconds'])
    for e in a.lines(d/'phase/rotation-pairs/timing.jsonl'):
        add('prot6',e['event'] if e['event'] in ('checkpoint','initialization') else 'inference_evaluation_combined',e['end']-e['start'])
    support=a.get(d/'phase/source-support.json',{})
    add('prot6','initialization',support.get('initialization_seconds'))
    add('prot6','inference_evaluation_combined',support.get('inference_evaluation_seconds'))
    for e in a.lines(d/'phase/array-frame/timing.jsonl'):
        add('prot6',e['event'] if e['event'] in ('initialization','checkpoint','training') else 'inference_evaluation_combined',e['end']-e['start'])
    physical=a.get(d/'phase/array-frame/physical-development.json',{})
    add('prot6','initialization',physical.get('initialization_seconds'))
    add('prot6','inference_evaluation_combined',physical.get('inference_evaluation_seconds'))
    frame_rooms=a.get(d/'phase/array-frame/rooms.json',{})
    add('prot6','initialization',frame_rooms.get('initialization_seconds'))
    add('prot6','inference_evaluation_combined',frame_rooms.get('inference_evaluation_seconds'))
    large=phase['batch512']['cursor'] or {}
    add('prot6','training',large.get('training_seconds'))
    add('prot6','training_diagnostics',large.get('probe_seconds'))
    for e in a.lines(d/'phase/transition-batch512/timing.jsonl'):
        add('prot6',e['kind'] if e['kind'] in ('initialization','checkpoint') else 'inference_evaluation_combined',e['end']-e['start'])
    for name,v in phase['batch512_controls'].items():
        add('prot6','training',v['cursor']['training_seconds'])
        add('prot6','training_diagnostics',v['cursor']['probe_seconds'])
        for e in a.lines(d/'phase/batch512-optimizer'/name/'timing.jsonl'):
            add('prot6',e['kind'] if e['kind'] in ('initialization','checkpoint') else 'inference_evaluation_combined',e['end']-e['start'])
    for v in phase['eight_training'].values():
        add('prot6','training',v['cursor']['training_seconds'])
    for path in (d/'phase/eight-training').glob('*/timing.jsonl'):
        for e in a.lines(path):
            add('prot6',e['kind'] if e['kind'] in ('initialization','checkpoint') else 'inference_evaluation_combined',e['end']-e['start'])
    for path in d.glob('phase/channel-*/*.json'):
        v=a.get(path)
        add('prot6','initialization',v['initialization_seconds'])
        add('prot6','inference_evaluation_combined',v['inference_evaluation_seconds'])
    gem=data['gemma']
    add('gemma6','training',gem['training_seconds']);add('gemma6','checkpoint',gem['save_seconds'])
    for e in gem['init']:add('gemma6','initialization',e['end']-e['start'])
    for p in [*(d/'gemma').glob('dev-*.json'),*(d/'gemma/matched-dev').glob('dev-*.json')]:
        for r in a.get(p)['rows']:
            add('gemma6','inference',r.get('generation_seconds'))
            add('gemma6','inference_evaluation_combined',r.get('teacher_seconds'))
    for p in (d/'gemma').glob('tasks-*/*.json'):
        r=a.get(p)
        add('gemma6','inference_evaluation_combined',r['teacher_seconds'])
        add('gemma6','inference',r['total_seconds']-r['teacher_seconds'])
    for p in (d/'community').glob('*.json'):
        r=a.get(p)
        if 'inference_seconds' in r:
            add('c2','inference',r['inference_seconds'])
            add('c2','evaluation',r['seconds']-r['inference_seconds'])
        else:add('c2','inference_evaluation_combined',r['seconds'])
    for p in (d/'stft').glob('*.json'):
        r=a.get(p)
        add('stft6','initialization',r.get('initialization_seconds'))
        add('stft6','inference',sum(r[k]['seconds'] for k in ('single','batch','single_using_b8','batch_using_b1')))
        add('stft6','evaluation',r.get('evaluation_seconds'))
    for filename in ('stft-downstream.json','stft-inverse.json'):
        v=a.get(d/filename,{})
        add('stft6','initialization',v.get('initialization_seconds'))
        add('stft6','inference',v.get('inference_and_capture_seconds'))
        add('stft6','evaluation',v.get('evaluation_seconds'))
    fft=a.get(d/'stft-fft.json',{})
    add('stft6','initialization',fft.get('initialization_seconds'))
    add('stft6','inference_evaluation_combined',fft.get('inference_and_capture_seconds'))
    edges=a.get(d/'stft-edges.json',{})
    add('stft6','initialization',edges.get('initialization_seconds'))
    add('stft6','inference',edges.get('inference_seconds'))
    add('stft6','evaluation',edges.get('numerical_comparison_and_peak_seconds'))
    import datetime
    c1root=d.parent/'diarizen-v2-followup/full-meeting'
    seen_c1=set()
    for item in rows:
        if item['job']!='c1' or item['kind']!='process-start':continue
        argv=item['args']
        if not any(arg.endswith('/overnight.py') for arg in argv):continue
        identity=(item['pid'],tuple(argv))
        if identity in seen_c1:continue
        seen_c1.add(identity)
        folder=Path(argv[-1])
        if 'compare' in argv:
            done=folder/'stages.json'
            if done.exists():add('c1','evaluation',done.stat().st_mtime-item['at'])
            continue
        runtime=a.get(folder/'runtime.json')
        if not runtime:continue
        begin=datetime.datetime.fromisoformat(runtime['started_utc']).timestamp()
        add('c1','initialization',begin-item['at'])
        receipt=a.get(folder/'receipt.json')
        progress=a.get(folder/'progress.json',{})
        if receipt:add('c1','inference',receipt['inference_seconds'])
        elif 'elapsed_s' in progress:add('c1','inference',progress['elapsed_s'])
    for stamp in c1root.glob('*/*/inference.json'):
        score=stamp.parent/'score.json'
        if stamp.stat().st_mtime>=a.START and score.exists():
            add('c1','evaluation',score.stat().st_mtime-stamp.stat().st_mtime)
    di=a.get(d/'dicow/comparison.json')
    if di:
        r=di['decode_timing']
        attempt=next(i for i in data['resources']['tail6']['intervals'] if i['begin']<=r['begin']<=i['end'])
        # Kernel process creation precedes the guard's post-Popen timestamp slightly.
        starts=[v['at'] for v in rows if v['job']=='tail6' and v['kind']=='process-start'
                and attempt['begin']-0.1<=v['at']<=r['begin'] and any(q.endswith('dicow.py') for q in v['args'])]
        if starts:add('tail6','initialization',r['begin']-max(attempt['begin'],max(starts)))
        add('tail6','inference',r['end']-r['begin'])
        add('tail6','evaluation',di['evaluation_seconds'])
    for p in (d/'nemo').rglob('timing.json'):
        r=a.get(p)
        add('nemo6','initialization',r['init'])
        add('nemo6','inference',r['frontend'])
        add('nemo6','inference_evaluation_combined',r['forward_and_trace'])
    for job,res in data['resources'].items():
        s=items[job]
        s['unattributed_including_exit']=max(0.,res['child_wall_seconds']-sum(s.values()))
    return dict(items)
