"""Prepare, dry-check or run one original/lean whole-manifest GPU trace pair."""
import argparse
from contextlib import ExitStack
import fcntl
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'card-gpu'))
import launch as card

CASES = {'sdm/0.32':'TS3003c','ali-far/0.64':'R8008_M8014','ali-near/30.4':'R8009_M8028',
         'nsf-sc/30.4':'S32102221','nsf-sc/0.64':'S32022101','nsf-mhm/1.04':'S32025401',
         'nsf-mhm/0.64':'S32346101','nsf-mhm/0.32':'S32257501'}
ARM = ('official','patch')
PATCH_HASH = '9483387f36d7bc1b901faa83d47cd003483841dec1c68e51082c9d36732c4fa0'


def prepare(root,art,reg,stack,case,smoke=False):
    channel,latency=case.split('/')
    job, = [j for j in reg['jobs'] if (j['channel'],j['latency'],j['stack'])==(channel,latency,stack)]
    name,native=card.prepare(art,reg,job,root)
    common=root/name/'audio.jsonl'
    rows=list(map(json.loads,common.read_text().splitlines()))
    assert len(rows)==card.COUNTS[channel] and CASES[case] in [Path(r['audio_filepath']).stem for r in rows]
    if smoke:
        # Only the separate CPU plumbing test uses two short rows and FP32.
        sample=next(r for r in rows if Path(r['audio_filepath']).stem==CASES[case])
        other=next(r for r in rows if r!=sample)
        common.write_text(''.join(json.dumps(dict(r,offset=24.0,duration=d))+'\n' for r,d in [(other,4.8),(sample,4.56)]))
    jobs={}
    for arm in ARM:
        dest=root/arm
        dest.mkdir()
        shutil.copyfile(common,dest/'audio.jsonl')
        options=[a for a in native[3:] if a.split('=')[0] not in ('out_rttm_dir','out_preds_tensors')]
        if smoke: options[options.index('precision=bf16')]='precision=32'
        options.extend(['out_rttm_dir='+json.dumps(str(dest/'rttm')), 'out_preds_tensors='+json.dumps(str(dest/'predictions.pt'))])
        cmd=[native[0],'-IB',str(HERE/'trace_worker.py'),arm,CASES[case],native[2],str(common),*options]
        jobs[arm]=dict(infer=cmd, native=[*native[:3],*options], score=card.score_command(native[0],dest))
        card.write(dest/'command.json',cmd)
    return jobs


def compare(left,right):
    """Compares either a within-stack route pair or the same route across stacks."""
    if left.samefile(right):
        raise ValueError('Two distinct trace runs are required')
    a,b=[card.read(p/'trace.json') for p in (left,right)]
    for k in ('uid','cpu_smoke','steps','end','batch_start','row_index','sample_lengths','pcm',
              'rows_seen','expected_steps','feature_lengths'):
        if a[k]!=b[k]:
            raise ValueError(f'Incompatible trace coverage or input at {k}')
    if a['mode']!=b['mode'] and (a['torch']!=b['torch'] or {a['mode'],b['mode']}!=set(ARM)):
        raise ValueError('Route comparison requires a common installation')
    changes={k:{'unequal_steps':0,'first':None} for k in ('chunk','encoder','cache','posterior')}
    with gzip.open(left/'steps.jsonl.gz','rt') as la, gzip.open(right/'steps.jsonl.gz','rt') as lb:
        end=0
        for i,(x,y) in enumerate(zip(la,lb,strict=True)):
            x,y=json.loads(x),json.loads(y)
            assert x['step']==y['step']==i and x['posterior'][:2]==y['posterior'][:2]
            assert end==x['posterior'][0]<x['posterior'][1]
            end=x['posterior'][1]
            for k,v in changes.items():
                if x[k]!=y[k]:
                    v['unequal_steps']+=1
                    if v['first'] is None:
                        v['first']=dict(step=i, left=x[k], right=y[k])
        assert i+1==a['steps'] and end==a['end']
    cmd=card.read(left/'command.json')
    cmd=[cmd[0],'-IB',str(card.BASE/'tools/nemo_compare_runs.py'),'compare',str(left),str(right)]
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/'endpoints.json'
        result=subprocess.run(cmd+['--json',str(out)],env=card.clean(),stdout=subprocess.DEVNULL)
        data=card.read(out)
        assert result.returncode==int(not data['identical'])
        assert all(data[k] for k in ('same_ids_same_order','counts_consistent','settings_equal','model_equal','manifest_equal',
                                     'bitwise_agrees_with_hashes','rttm_same_names')) and not data['duplicates']
        assert data['recordings']==data['rttm_files']==[a['rows_seen'],b['rows_seen']]
    scores=[card.read(p/'score.json') for p in (left,right)]
    return dict(left=str(left),right=str(right),uid=a['uid'],cpu_smoke=a['cpu_smoke'],steps=a['steps'],
                features_equal=a['features']==b['features'],stages=changes,
                all_outputs_identical=scores[0]==scores[1] and data['identical'] and a['features']==b['features'] and all(
                    v['unequal_steps']==0 for v in changes.values()),
                posteriors_and_RTTMs=data, scores=scores)


def dry(art,reg):
    # Share the official config/lock/parser checks for all trace commands, with CUDA hidden.
    proof={}
    for stack in card.STACKS:
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            work=Path(tmp)
            commands={}
            for case in CASES:
                case_dir=work/case.replace('/','-')
                case_dir.mkdir()
                jobs=prepare(case_dir,art,reg,stack,case)
                for arm,j in jobs.items():
                    assert j['infer'][7:]==j['native'][3:]
                    commands[case+'-'+arm]=dict(infer=j['native'],score=j['score'])
            req,result=work/'request.json',work/'result.json'
            card.write(req,dict(lock=str(card.BASE/f'locks/environments/nemotron-official-{stack}.txt'),
                                script=str(art/'src/nemotron'/card.SCRIPT),commands=commands))
            subprocess.run([card.python(art,stack),'-IB',card.HERE/'stack_check.py',req,result],
                           env=card.clean(),cwd=work,check=True)
            proof[stack]=card.read(result)
            proof[stack].pop('site')
    return dict(cases=CASES,checks=proof,registration_sha256=card.sha(card.REGISTER),
                observer_sha256=card.sha(HERE/'trace_worker.py'),launcher_sha256=card.sha(Path(__file__)),
                patch_sha256=PATCH_HASH,inference_processes_started=0)


def execute(args,art,reg,root,smoke=False):
    stack,case=args.stack,args.case
    selector=None
    with ExitStack() as locks:
        fds=[]
        if not smoke:
            initial=card.check_stage('initial',root,args.capture_volume or root,args.seconds,args.gpu)
            selector=initial['hardware']['uuid']
            for name in ('large-gpu.lock','dicow-second-gpu.lock'):
                file=locks.enter_context((art/name).open('a'))
                fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
                fds.append(file.fileno())
            with tempfile.TemporaryDirectory() as tmp:
                preflight=card.preflight(art,reg,Path(tmp))
        root.mkdir(parents=True,exist_ok=False)
        if not smoke: card.write(root/'preflight.json',preflight)
        jobs=prepare(root,art,reg,stack,case,smoke)
        for arm,job in jobs.items():
            dest=root/arm
            if not smoke:
                card.check_stage(arm,root,args.capture_volume or root,args.seconds,selector,
                                 card.python(art,stack),dest/'admission.json')
            env=card.clean(selector or '')
            if smoke: env['TRACE_CPU_SMOKE']='1'
            with (dest/'inference.log').open('x') as log:
                subprocess.run(job['infer'],cwd=dest,env=env,stdout=log,stderr=subprocess.STDOUT,
                               timeout=args.seconds,pass_fds=fds,check=True)
            if not smoke:
                card.check_stage(arm+'/score',root,args.capture_volume or root,300,receipt_file=dest/'score-admission.json')
            with (dest/'score.log').open('x') as log:
                subprocess.run(job['score'],cwd=dest,env=card.clean(),stdout=log,stderr=subprocess.STDOUT,
                               timeout=300,check=True)
        result=compare(*(root/arm for arm in ARM))
        card.write(root/'comparison.json',result)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    d=sub.add_parser('dry')
    d.add_argument('--out',type=Path,required=True)
    for name in ('run','smoke'):
        p=sub.add_parser(name)
        p.add_argument('--stack',choices=card.STACKS,default='cu13')
        p.add_argument('--case',choices=CASES,default='sdm/0.32')
        p.add_argument('--out',type=Path,required=True,help='fresh directory')
        p.add_argument('--gpu',default='0')
        p.add_argument('--capture-volume',type=Path)
        p.add_argument('--seconds',type=int,default=7200)
    c=sub.add_parser('compare')
    c.add_argument('left',type=Path)
    c.add_argument('right',type=Path)
    c.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if not __debug__: parser.error('requires assertions')
    if args.action=='compare':
        card.write(args.out,compare(args.left.resolve(),args.right.resolve()))
        return
    art=(card.BASE/'.artifacts').resolve()
    reg=card.read(card.REGISTER)
    assert card.sha(card.BASE/'tools/nemotron_lean_frontend.py')==PATCH_HASH
    assert card.sha(art/'src/nemotron'/card.SCRIPT)==reg['script_sha256']
    if args.action=='dry':
        card.write(args.out,dry(art,reg))
    else:
        if args.capture_volume and not args.capture_volume.is_dir(): parser.error('missing capture filesystem')
        if args.seconds<=0: parser.error('requires a positive stage timeout')
        execute(args,art,reg,args.out.resolve(),args.action=='smoke')


if __name__=='__main__':
    try:
        main()
    except card.resources.Refused as exc:
        print(json.dumps(exc.receipt))
        sys.exit(2)
