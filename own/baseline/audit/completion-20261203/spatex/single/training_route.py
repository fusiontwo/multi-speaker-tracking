"""Isolate the verified single-target renderer fix on the original fixed-4 training entry point."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent/'continuation'))
import native_gate

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
ART=(ROOT/'.artifacts').resolve()
UPSTREAM=ART/'src/spatex'
BASE_REVISION='9d0cd2d5eaffb0af20aa1a3e458a56afe2411f05'
DIFF=ROOT/'audit/spatex-full-pair-training/direction/preserve-rendered-azimuth.patch'
OUT=ART/'outputs/spatex-fixed4-single-radial-20261203'
DATA=Path('src/training/dataset.py')
FIXED_SHA='615ea807b5a6d09686f31f5e62c81f757284ee941dbc3eef6444a06df2696d75'
RECIPE=ROOT/'recipes/spatex_fixed4_full_20261202.sh'

def prepare():
    if hashlib.sha256(DIFF.read_bytes()).hexdigest()!=FIXED_SHA:
        raise RuntimeError('Renderer patch differs from the validated repair')
    files=subprocess.check_output(['git','-C',str(UPSTREAM),'ls-tree','-r',BASE_REVISION,'src','configs'],text=True)
    OUT.mkdir(parents=True,exist_ok=True)
    destination=OUT/'source'
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        clone=Path(tmp)/'source'
        for entry in files.splitlines():
            info,rel=entry.split('\t',1)
            mode,kind,blob=info.split()
            assert mode=='100644' and kind=='blob'
            content=(UPSTREAM/rel).read_bytes()
            assert hashlib.sha1(b'blob '+str(len(content)).encode()+b'\0'+content).hexdigest()==blob
            copy=clone/rel
            copy.parent.mkdir(parents=True,exist_ok=True)
            copy.write_bytes(content)
        subprocess.run(['patch','--quiet','--batch','-p1','-i',str(DIFF)],cwd=clone,check=True)
        if destination.exists():
            expected={p.relative_to(clone):p.read_bytes() for p in clone.rglob('*') if p.is_file()}
            actual={p.relative_to(destination):p.read_bytes() for p in destination.rglob('*') if p.is_file()}
            if expected!=actual:
                raise ValueError('Existing isolated source has different files')
        else:
            clone.rename(destination)
    return destination

def paths(arm):
    if arm == 'original':
        return OUT/'gates-original', OUT/'train-original'
    return OUT/'gates', OUT/'train'


def recipe(arm='radial'):
    original=RECIPE.read_bytes()
    if hashlib.sha256(original).hexdigest() != '0e71fe9220da3960729c0be407c6bb4758e444a950dfcf23be263ba040880bd0':
        raise ValueError('Fixed-4 training recipe differs from the verified full driver')
    src=original.decode()
    gate_dir, train_dir = paths(arm)
    for before,after in [('X=$R/outputs/spatex-fixed4-full','X=$R/'+str(train_dir.relative_to(ART))),
                         ('--reserve 8000000000 --capture-seconds 30274',
                          '--reserve 12500000000 --capture-seconds 30274'),
                         ('gate4=$R/outputs/spatex-fixed4-retrain-20261202/gates/gate4.json',
                          'gate4=$R/'+str((gate_dir/'gate4.json').relative_to(ART)))]:
        assert src.count(before)==1
        src=src.replace(before,after)
    return src

def bounded_foreground():
    return (os.environ.get('BASELINE_WORKER_UNIT') == 'baseline-dec05-spgate6' and
            'baseline-dec05-spgate6.service' in Path('/proc/self/cgroup').read_text())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('operation',choices=['prepare','check','advance','gate4','full'])
    parser.add_argument('--arm',choices=['original','radial'],default='radial')
    args=parser.parse_args()
    op,arm=args.operation,args.arm
    native=OUT/'native-cuda'
    cfg=ART/'outputs/spatex-fixed4-retrain-20261202/run/config.json'
    if op in ('advance','gate4'):
        if not all((native/k/'done.json').is_file() for k in ('original','radial','release')):
            print('Native endpoint panels are incomplete.')
            return
        admission=native_gate.assess(native,cfg)
        selection=native/'gate3-admission.json'
        if selection.exists():
            assert native_gate.read(selection)==admission
        else:
            from gate4_resume import write_json
            write_json(selection,admission)
        if admission['selected_arm'] is None:
            print(admission['decision'],admission['panels'])
            return
        if op=='gate4' and arm!=admission['selected_arm']:
            raise ValueError('Gate 3 selected a different renderer')
        arm=admission['selected_arm']
    gate_dir,unused_train_dir=paths(arm)
    proof=gate_dir/'gate4.json'
    if op=='advance':
        enqueue('fixed-gate4','gate4',arm)
        return
    if op=='gate4':
        if not bounded_foreground() and 'baseline-fixed-gate4-1204.service' not in Path('/proc/self/cgroup').read_text():
            enqueue('fixed-gate4','gate4',arm)
            return
        tree=prepare() if arm=='radial' else UPSTREAM
        gate_dir.mkdir(parents=True,exist_ok=True)
        if not proof.exists():
            overlays=ROOT/'tools/spatex_fixed4_compat'
            env={**os.environ,'SPATEX_OFFICIAL_ROOT':str(tree),'SPATEX_GATE3_SHA256':native_gate.sha(selection),
                 'SPATEX_CKPT_BLOCKS':'1','PYTHONDONTWRITEBYTECODE':'1','TORIO_USE_FFMPEG_VERSION':'5',
                 'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'1','PRA_NUM_THREADS':'2'}
            subprocess.run(['flock',ART/'large-gpu.lock','flock',ART/'dicow-second-gpu.lock','taskset','-c','4,5',
                            ART/'env/spatex-train-gpu/bin/python','-IB',overlays/'gates.py','--mode','val','--device','cuda',
                            '--threads','2','--fraction','0.70','--val_scenes','200','--chunk','600','--chunks','2','--out',proof],
                           cwd=tree,env=env,check=True)
        if native_gate.read(proof)['gate4_pass']:
            enqueue('fixed-full','full',arm)
        return
    if op=='full':
        report=json.loads(proof.read_bytes()) if proof.is_file() else {}
        if report.get('gate4_pass') is not True or report.get('mode')!='val':
            raise SystemExit('The fixed-4 Gate 4 has no passing validation receipt.')
        admission=native_gate.assess(native,cfg)
        selection=native/'gate3-admission.json'
        assert admission['selected_arm']==arm and native_gate.read(selection)==admission
        if report.get('gate3_sha256')!=native_gate.sha(selection):
            raise ValueError('Gate 4 did not use the admitted Gate 3 result')
        required=(report.get('val_scenes'),report.get('chunk_scenes'),report.get('chunks'))
        values=report.get('val_si_snri',[])
        if required!=(200,600,2) or len(values)!=3 or not (values[0]<values[1]<values[2] and values[2]>=1):
            raise SystemExit('The Gate 4 receipt does not satisfy the registered 200-scene validation protocol.')
        if not bounded_foreground() and 'baseline-fixed-full-1204.service' not in Path('/proc/self/cgroup').read_text():
            enqueue('fixed-full','full',arm)
            return
        if report.get('start_sha256')!='35e6745b525d733f2cb791e4a48bdc78d66f94641e1d1fbc0cbfe5e6283ddbb6':
            raise ValueError('Gate 4 started at a different checkpoint')
        curve=report['curve']
        assert [r['scenes_after_run1'] for r in curve]==[0,600,1200]
        checked=[(report['resume_checkpoint'],report['resume_sha256'])]
        checked.extend((r['validation_manifest'],r['validation_sha256']) for r in curve)
        for path,h in checked:
            file=Path(path).resolve(strict=True)
            assert file.parent==proof.parent.resolve()
            with file.open('rb') as stream:
                assert hashlib.file_digest(stream,'sha256').hexdigest()==h
    code=prepare() if arm=='radial' else UPSTREAM
    if op=='full' and report.get('renderer_sha256')!=native_gate.sha(code/DATA):
        raise ValueError('The validated renderer differs from the selected full training source')
    env={**os.environ,'SPATEX_OFFICIAL_ROOT':str(code),'PYTHONDONTWRITEBYTECODE':'1','TORIO_USE_FFMPEG_VERSION':'5'}
    if op=='prepare':
        print(code)
        return
    if op=='check':
        subprocess.run(['bash','-n'],input=recipe(arm),text=True,check=True)
        env.update(SPATEX_CHECKPOINT_EVERY_STEPS='100',SPATEX_SEGMENT_EPOCHS='1',CUDA_VISIBLE_DEVICES='')
        subprocess.run([str(ART/'env/spatex-train-gpu/bin/python'),'-IB',str(ROOT/'tools/spatex_fixed4_compat/train_overlay.py'),'--help'],
                       env=env,cwd=code,check=True,stdout=subprocess.DEVNULL)
        return
    os.execvpe('bash',['bash','-c',recipe(arm),str(RECIPE),'--loaded-job-script'],env)


def enqueue(unit, operation, arm):
    if bounded_foreground():
        subprocess.run([sys.executable, '-IB', str(Path(__file__).resolve()), operation, '--arm', arm], check=True)
        return
    if os.environ.get('BASELINE_WORKER_UNIT') == 'baseline-dec05-g7':
        from datetime import datetime
        from zoneinfo import ZoneInfo
        if datetime.now(ZoneInfo('Asia/Seoul')) < datetime(2026, 12, 5, 11, 50, tzinfo=ZoneInfo('Asia/Seoul')):
            subprocess.run([sys.executable, '-IB', str(Path(__file__).resolve()), operation, '--arm', arm], check=True)
        return
    if subprocess.run(['systemctl','--user','is-active','--quiet','baseline-'+unit+'-1204.service']).returncode==0:
        return
    subprocess.run(['bash',HERE.parents[1]/'resources/bound.sh',unit,'15','19','17','--start-ram','42','--gpu',
                    '--','python3','-IB',Path(__file__).resolve(),operation,'--arm',arm],cwd=ROOT,check=True)

if __name__=='__main__':
    sys.path.insert(0,str(ROOT/'tools/spatex_fixed4_compat'))
    main()
