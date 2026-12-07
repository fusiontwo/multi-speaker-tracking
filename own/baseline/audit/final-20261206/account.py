"""Build the end-of-window resource and endpoint tables from committed evidence."""
from collections import defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time

D=Path(__file__).resolve().parent
ROOT=D.parents[1]
A=ROOT/'.artifacts'
OLD=D.parent/'completion-20261203'
START=datetime.fromisoformat('2026-12-06T16:15:11+09:00').timestamp()
SAVE=START+12*3600-600
END=START+12*3600
M=A/'outputs/spatex-fixed4-single-radial-20261203/matched-supervision'
JOBS={'spx6':240,'spgate6':0,'phase6':210,'pfix6':0,'pgate6':0,'prot6':0,'gemma6':180,'tail6':15,'stft6':20,'nemo6':25,'dix6':20,'c1':None,'c2':None,'fixed-shared-objective':None}
def get(p,default=None):
    if p.is_file():return json.loads(p.read_bytes())
    if p.is_symlink() and p.is_relative_to(D/'phase'):
        archive=D/'phase-trace-storage'/p.relative_to(D/'phase').with_suffix('.json.zst')
        if archive.is_file():return json.loads(subprocess.check_output(['zstd','-qdc',archive]))
    return default
def lines(p):
    return [json.loads(l) for l in p.read_bytes().splitlines() if l.strip()] if p.is_file() else []
def mean(xs):return statistics.mean(xs) if xs else None
def dumps(p,v):
    t=p.with_suffix('.pending')
    t.write_text(json.dumps(v,indent=1,ensure_ascii=False)+'\n')
    t.replace(p)
def compact(pos):
    return str(pos.relative_to(ROOT)) if pos.is_relative_to(ROOT) else str(pos)

def gain_reversal(rows):
    by_scene=defaultdict(dict)
    for row in rows:
        if row['level'] in (-9,9):
            by_scene[row['scene']][row['level']]=row
    pairs=[scene for scene in by_scene.values() if -9 in scene and 9 in scene]
    def selects(row,indices):
        return row['chosen'][:2]==indices
    return dict(scenes=len(pairs),
                loudest_for_both_cues_and_gains=sum(all(selects(r,[1-r['quiet_target']]*2) for r in sc.values()) for sc in pairs),
                correct_for_both_cues_and_gains=sum(all(selects(r,[0,1]) for r in sc.values()) for sc in pairs),
                first_speaker_for_both_cues_and_gains=sum(all(selects(r,[0,0]) for r in sc.values()) for sc in pairs))

def interval_seconds(periods):
    total=0.
    last=0.
    for begin,end in sorted(periods):
        total+=max(0.,end-max(begin,last))
        last=max(last,end)
    return total

def resource():
    result={}
    now=min(time.time(),END)
    last_admission=min(now,SAVE)
    q=lines(D/'dispatch.jsonl')
    b=[r for r in lines(OLD/'resources/bounded-events.jsonl') if START<=r['at']<=END]
    for job,mins in JOBS.items():
        journal=subprocess.run(['journalctl','--user','-u','baseline-dec05-'+job,'_COMM=systemd','--since','@'+str(int(START)),'-o','json','--no-pager'],capture_output=True,text=True,check=True)
        js=[json.loads(l) for l in journal.stdout.splitlines() if l.startswith('{')]
        unitstarts=[];unitends=[];oom=[]
        for z in js:
            ts=int(z['__REALTIME_TIMESTAMP'])/1e6
            msg=z['MESSAGE']
            if msg.startswith('Started baseline-dec05-'):unitstarts.append(ts)
            if any(k in msg for k in (': Consumed ',': Deactivated successfully',': Failed with result','Stopped baseline-dec05-')):unitends.append(ts)
            if ': Failed with result \'oom-kill\'' in msg:oom.append(ts)
        events=[r for r in b if r['name']==job]
        intervals=[]
        for i,r in enumerate(events):
            if r['event']!='start':continue
            nextstart=next((x['at'] for x in events[i+1:] if x['event']=='start'),END+1)
            until=next((x['at'] for x in events[i+1:] if x['at']<nextstart and x['event'] in ('exit','guard-stop')),None)
            closed=until is not None
            if until is None:until=next((t for t in unitends if r['at']<=t<nextstart),now)
            intervals.append(dict(begin=r['at'],end=min(now,until),guard_receipt=closed))
        admissions=[]
        for i,t in enumerate(unitstarts):
            lim=unitstarts[i+1] if i+1<len(unitstarts) else END
            if t<=now:admissions.append((t,min([now,*[w for w in unitends if t<=w<lim],*[x['begin'] for x in intervals if t<=x['begin']<lim]])))
        stops=[x for x in events if x['event']=='guard-stop']
        explicit=[r for r in lines(D/'processes.jsonl') if r['kind']=='full-psi-stop' and r['job']==job]
        for stop in explicit:
            if not any(abs(stop['at']-other['at'])<=5 for other in stops):stops.append(stop)
        stops.sort(key=lambda row:row['at'])
        result[job]=dict(allocation_minutes=mins,observed_admission_seconds=interval_seconds(admissions),admission_intervals=admissions,
            child_wall_seconds=sum(x['end']-x['begin'] for x in intervals),
            intervals=intervals,guard_stops=len(stops),guard_receipts=stops,oom_count=len(oom),
            resource_denials=[x for x in q if x['job']==job and x['event'] in ('resource-blocked','admission-blocked')],
            restarts_after_interruption_seconds=[min([i['begin'] for i in intervals if i['begin']>x['at']],default=now)-x['at'] for x in stops])
    result['dix6']['passive_external_asset_wait_seconds']=interval_seconds((r['begin'],r['at']) for r in q if r['job']=='dix6' and r['event']=='passive-asset-wait')
    # DiariZen tracks the pre-admission 46 GiB wait even without a transient unit.
    c1=sorted(lines(D/'diarizen.jsonl'),key=lambda x:x['at'])
    blocked_since=None
    intervals=[]
    for event in c1:
        if event['event']=='resource-blocked' and blocked_since is None:
            blocked_since=event['at']
        elif event['event']=='admit' and blocked_since is not None:
            intervals.append((blocked_since,event['at']))
            blocked_since=None
    if blocked_since is not None:intervals.append((blocked_since,last_admission))
    result['c1']['pre_admission_intervals']=intervals
    for name,value in result.items():
        # Denials are sampled roughly every dispatcher iteration. Count the union of
        # measured periods until the next attempt, stopping at grant or queue rotation.
        observations=sorted((row for row in q if row['job']==name and row['at']<=last_admission),key=lambda row:row['at'])
        periods=[]
        for index,row in enumerate(observations):
            if row['event'] not in ('resource-blocked','admission-blocked'):continue
            next_at=observations[index+1]['at'] if index+1<len(observations) else now
            periods.append((row['at'],min(next_at,row['at']+15,last_admission)))
        spans=value.setdefault('pre_admission_intervals',periods)
        value['pre_admission_resource_wait_seconds']=interval_seconds(spans)
    return result

def spatex():
    import torch
    dev={}
    folder=D/'spx-dev'
    panels=[(p,get(p),True) for p in folder.glob('*/*/*.json')]
    for partial in folder.glob('*/*/*-rows'):
        p=partial.with_name(partial.name.removesuffix('-rows')+'.json')
        if p.exists():continue
        rows=[get(f) for f in sorted(partial.glob('*.json'))]
        if rows:panels.append((p,dict(rows=rows,evaluation_seconds=sum(v['seconds'] for v in rows)),False))
    for p,r,complete in panels:
        groups=defaultdict(list)
        for row in r['rows']:groups[row['condition']].append(row)
        out={}
        for name,rows in groups.items():
            y=[a['outputs'] for a in rows]
            metrics={}
            for label,route in [('same_enrollment',(0,1)),('matching_enrollment',(0,2))]:
                outputs=[(row,row['outputs'][j]) for row in rows for j in route]
                unequal=[(row,v) for row,v in outputs if max(row['power'])/min(row['power'])>1.001]
                quiet=[(row,v) for row,v in unequal if row['power'][v['target']]<max(row['power'])]
                metrics[label]=dict(joint=sum(all(ys[j]['chosen']==ys[j]['target'] for j in route) for ys in y),n=len(rows),
                    selected=sum(v['chosen']==v['target'] for _,v in outputs),outputs=len(outputs),
                    target_si_snri=mean([v['sisnri'] for _,v in outputs]),loss=mean([v['loss'] for _,v in outputs]),
                    quiet_correct=sum(v['chosen']==v['target'] for _,v in quiet),quiet_count=len(quiet),
                    loudest_selected=sum(row['power'][v['chosen']]==max(row['power']) for row,v in unequal),unequal_outputs=len(unequal))
            out[name]=metrics
        dev[str(p.relative_to(D/'spx-dev'))]=dict(evaluation_seconds=r['evaluation_seconds'],conditions=out,complete=complete,saved_rows=len(r['rows']))
    arms={}
    for arm in ('single','paired','corrected'):
        stages={}
        for stage in ('four','levels','natural'):
            folder=M/arm/stage
            cp=folder/'checkpoint.pt'
            if not cp.is_file():continue
            model=torch.load(cp,map_location='cpu',mmap=True,weights_only=False)
            steps={int(v['step']) for v in model['optimizer']['state'].values()}
            assert steps=={model['global_step']}
            curve=model['training_curve']
            evals={}
            for file in sorted(folder.glob('eval-*.json')):
                val=get(file)
                def metrics(rows):
                    quiet=[r for r in rows if r['quiet_correct'] is not None]
                    return dict(n=len(rows),joint=sum(r['joint'] for r in rows),quiet=sum(r['quiet_correct'] for r in quiet),gain_reversal=gain_reversal(rows),
                        quiet_n=len(quiet),target_si_snri=mean([i for r in rows for i in r['requested_si_snri']]))
                detail={k:metrics(v) for k,v in val.items() if isinstance(v,list) and v and isinstance(v[0],dict) and 'requested_si_snri' in v[0]}
                evals[val['step']]=dict(**detail,passed=val['passed'],development_passed=val.get('development_passed'))
            h=get(folder/'independent-holdout.json')
            stages[stage]=dict(checkpoint=compact(cp),stage_updates=model['stage_step'],global_step=model['global_step'],
                adam_step=next(iter(steps)),optimizer_and_rng=True,train_seconds=sum(v['seconds'] for v in curve),
                active_seconds=model['active_seconds'],loss_first10=mean([v['loss'] for v in curve[:10]]),
                loss_last10=mean([v['loss'] for v in curve[-10:]]),evals=evals,holdout=metrics(h['rows']) if h else None)
            del model
        arms[arm]=stages
    return dict(arms=arms,dev=dev,selection=get(M/'holdout-selection.json'),matched_decision=get(D/'spx-done.json'))

def phase():
    out={}
    for p in sorted((D/'phase').glob('*/cursor.json')):
        if p.parent.name in ('geometry-curriculum','matched-transfer-24k','transition-batch512','array-frame'):continue
        c=get(p)
        rows=[r for f in sorted(p.parent.glob('curve-*.json')) for r in get(f) if r['i']<=c['updates']]
        unique={r['i']:r for r in rows}
        probes=[]
        if c['updates'] and p.parent.name in ('carry','moments_zero','paper_lr','low_lr'):
            boundary=(c['first_constant'] or {}).get('update',c['updates'])
            probes=[unique[i] for i in dict.fromkeys((1,boundary)) if i in unique]
        out[p.parent.name]=dict(cursor=compact(p),checkpoint=compact(p.parent/c['file']),updates=c['updates'],adam_step=c['adam_step'],
            samples=c['sample_exposure'],first_constant=c['first_constant'],train_seconds=c['train_seconds'],
            optimizer_probes=probes,
            inference_seconds=sum(v['inference_seconds'] for v in unique.values()),loss_first10=mean([v['loss'] for v in rows[:10]]),
            loss_last10=mean([v['loss'] for v in rows[-10:]]),endpoint=get(p.parent/'endpoint.json'))
    deform=D/'phase/geometry-curriculum'
    stages={name:get(deform/(name+'.json')) for name in ('radii','bearings','heights','channel_order') if (deform/(name+'.json')).exists()}
    gated={}
    for p in sorted((D/'phase/registered-gate4').glob('*/cursor.json')):
        c=get(p)
        gated[p.parent.name]=dict(cursor=c,checkpoint=compact(p.parent/c['file']),decision=get(p.parent/'decision.json'))
    pairs={}
    for p in sorted((D/'phase/rotation-pairs').glob('*/cursor.json')):
        c=get(p)
        pairs[p.parent.name]=dict(cursor=c,checkpoint=compact(p.parent/c['file']),development=get(p.parent/'dev.json'),unseen=get(p.parent/'unseen.json'))
    controls={}
    for cp in sorted((D/'phase/transition-controls').glob('*/cursor.json')):
        c=get(cp)
        controls[cp.parent.name]=dict(cursor=c,checkpoint=compact(cp.parent/c['file']),comparison=get(cp.parent/'comparison.json'))
    eight={}
    for cp in sorted((D/'phase/eight-training').glob('*/cursor.json')):
        c=get(cp)
        eight[cp.parent.name]=dict(cursor=c,checkpoint=compact(cp.parent/c['file']),development=get(cp.parent/'development.json'))
    batch_controls={p.parent.name:dict(cursor=get(p),endpoint=get(p.parent/'endpoint.json')) for p in (D/'phase/batch512-optimizer').glob('*/cursor.json')}
    return dict(batch512_controls=batch_controls,batch512=dict(cursor=get(D/'phase/transition-batch512/cursor.json'),endpoint=get(D/'phase/transition-batch512/endpoint.json')),eight_training=eight,transition_controls=controls,matched_exposure=dict(cursor=get(D/'phase/matched-transfer-24k/cursor.json'),comparison=get(D/'phase/matched-transfer-24k/comparison.json')),gate4=gated,paired_geometry=pairs,recovered_before_gate4=get(D/'phase/registered-gate4/recovered-development.json'),geometry_curriculum=dict(cursor=get(deform/'cursor.json'),stages=stages,initial=get(deform/'initial.json'),done=get(deform/'done.json')),branches=out,timing=lines(D/'phase/timing.jsonl'),completed=get(D/'phase/complete.json'),
                streams=get(D/'phase/stream-cursor-proof.json'))

def gemma():
    sys.path.insert(0,str(D))
    from gemma_journal import read_commits
    history, _, _ = read_commits(D/'gemma/commits.jsonl')
    path=D/'gemma/resume.pt'
    probes={}
    metadata={}
    if path.is_file():
        import torch
        model=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
        step=int(model['global_step'])
        steps={int(v['step']) for v in model['opt']['state'].values()}
        assert steps=={step} and len(model['history'])==step==model['next_sample']//8
        assert [v['step'] for v in history]==list(range(1,len(history)+1))
        if len(history)<step:
            for row in model['history'][len(history):]:
                history.append(dict(step=row['step'],ce=mean(row['loss']),train=row['seconds'],save=None))
        assert len(history)==step
        for row in model['history']:
            if row.get('lora_projector_delta'):
                probes[row['step']]=dict(delta=row['lora_projector_delta'],grad=row.get('lora_projector_preclip_l2',[]),
                                          token_losses=row.get('answer_token_diagnostics',[]))
        metadata=dict(adam=step,consumed_examples=model['next_sample'],unique_examples=len({tuple(i) for row in model['history'] for i in row['samples']}),
                       revision=model['revision'],lr=model['history'][-1]['lr'],rng_saved='rng' in model)
        del model
    output={}
    for p in [*sorted((D/'gemma').glob('dev-*.json')),*sorted((D/'gemma/matched-dev').glob('dev-*.json'))]:
        r=get(p)
        groups={}
        for split in ('train','val'):
            rows=[v for v in r['rows'] if v['split']==split]
            if not rows:continue
            correct=[];alternate=[];yes=0;gens=[];exact=[];field_hits=defaultdict(list)
            for v in rows:
                x,y=v['logp']['native'],v['logp']['opposite']
                correct.extend([x[0],y[1]]);alternate.extend([x[1],y[0]])
                yes+=int(x[0]>x[1] and y[1]>y[0])
                if len(v['generation'])==2:
                    sys.path.insert(0,str(OLD/'gemma'))
                    from paired_verdict import common, spatial_error
                    matrix=[[spatial_error('T1',g['text'],a) for a in v['answer']] for g in v['generation']]
                    gens.append(all(v is not None for l in matrix for v in l) and matrix[0][0]<matrix[0][1] and matrix[1][1]<matrix[1][0])
                    for response,answer in zip(v['generation'],v['answer'],strict=True):
                        predicted=common.parse_fields(response['text'])
                        expected=common.parse_fields(answer)
                        exact.append(predicted==expected)
                        for key,value in expected.items():
                            field_hits[key[0]].append(key in predicted and predicted[key]==value)
            effects={}
            for metric in ('logp','changed_answer_token_logp'):
                if any(metric not in v for v in rows):continue
                source=[v[metric] for v in rows]
                entries={}
                for label in source[0]:
                    vals=[x[label] for x in source]
                    if any(i is None for q in vals for i in q):continue
                    entries[label]=mean([q[0]-q[1] for q in vals])
                if 'native' in entries and 'opposite' in entries:
                    entries['correct_minus_alternative_native_and_opposite']=(entries['native']-entries['opposite'])/2
                effects[metric]=entries
            groups[split]=dict(conditions=effects,n=len(rows),teacher_forced_pairs=yes,generated_pairs=sum(gens),generated_n=len(gens),
                exact_generated_answers=[sum(exact),len(exact)],exact_generated_fields={k:[sum(hits),len(hits)] for k,hits in field_hits.items()},
                native_answer_ce=-mean([v['logp']['native'][0] for v in rows]),correct_logp=mean(correct),
                alternative_logp=mean(alternate),margin=mean(correct)-mean(alternate))
        output[r['step']]=dict(splits=groups,seconds=r['seconds'],same_renderer=r.get('matched_scene_renders',False))
    return dict(optimizer=metadata,parameter_updates=probes,updates=len(history),training_seconds=sum(v['train'] for v in history),save_seconds=sum(v['save'] for v in history if v['save'] is not None),
        updates_without_save_timing=sum(v['save'] is None for v in history),
        first10=mean([v['ce'] for v in history[:10]]),last10=mean([v['ce'] for v in history[-10:]]),evals=output,
        init=lines(D/'gemma/timing.jsonl'),checkpoint=compact(D/'gemma/resume.pt') if (D/'gemma/resume.pt').exists() else None)

def diversity():
    result={}
    for p in [*(D/'diverse').glob('*/progress.json'),*(D/'bearing-swap').glob('*/progress.json')]:
        r=get(p)
        r['evaluations']={}
        for e in p.parent.glob('*-dev.json'):
            trial=get(e)
            rows=trial['rows']
            unequal=[x for x in rows if x['quiet_target'] is not None]
            r['evaluations'][e.stem]=dict(global_step=trial['global_step'],n=len(rows),joint=sum(x['joint'] for x in rows),gain_reversal=gain_reversal(rows),
                equal_joint=sum(x['joint'] for x in rows if x['level']==0),equal_n=sum(x['level']==0 for x in rows),
                dev_loss=mean([y for x in rows for y in x.get('loss',[])]),
                quiet=sum(x['quiet_correct'] for x in unequal),quiet_n=len(unequal),
                loudest=sum(x['chosen'][i]!=x['quiet_target'] for x in unequal for i in (0,1)),
                directions=2*len(unequal),si_snri=mean([y for x in rows for y in x['requested_si_snri']]))
        r['folder']=str(p.parent)
        key=p.parent.name if p.parent.parent.name=='diverse' else 'bearing-swap/'+p.parent.name
        result[key]=r
    return result


def task_scores():
    out={}
    for folder in (D/'gemma').glob('tasks-*'):
        groups=defaultdict(list)
        for p in folder.glob('*.json'):
            row=get(p);groups[row['task']].append(row)
        out[folder.name]={k:dict(n=len(v),teacher=sum(x['teacher_correct'] for x in v),
                              generation=sum(x['free_pair']['strictly_prefers_own_on_both'] for x in v))
                          for k,v in groups.items()}
    return out


def gather():
    conditions=list(csv.DictReader((OLD/'conditions.csv').open()))
    assert len(conditions)==len({x['condition_id'] for x in conditions})==126
    approved=[r for r in conditions if r['approved']=='1']
    data=dict(conditions=dict(total=len(conditions),strict=sum(r['frozen_status']=='PASS' for r in conditions),
        approved=len(approved),approved_strict=sum(r['frozen_status']=='PASS' for r in approved)),
        resources=resource(),spatex=spatex(),phase=phase(),gemma=gemma())
    data['diversity']=diversity()
    data['gemma']['terminal_tasks']=task_scores()
    from intervals import durations
    data['measured_seconds']=durations(data)
    return data

if __name__=='__main__' and time.time()>=SAVE:
    dumps(D/'accounting.json',gather())
