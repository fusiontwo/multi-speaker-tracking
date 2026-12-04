"""Run one checkpointed inference worker at a time inside the run's systemd resource limits."""
import datetime,json,os,signal,subprocess,sys,time
from pathlib import Path

root=Path(__file__).resolve().parents[2]
rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST'); run=root/'runs'/rid
deadline=datetime.datetime.fromisoformat(json.loads((run/'configs/plan.json').read_text())['deadline']).timestamp()
env=os.environ|{'CUDA_VISIBLE_DEVICES':'','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','PYTHONPATH':':'.join(str(p) for p in [root,root/'common/evaluation',root/'evaluation'])}
def experiment(i):return next((root/'experiments').glob(f'E{i:02}_*'))
def result(i):return experiment(i)/'results'/rid
def script(i,name):return str(experiment(i)/'src'/(name+'.py'))
ev=str(root/'evaluation/.venv/bin/python');ac=str(root/'acoustic-only/.venv/bin/python')
asr=str(root.parents[1]/'motivation_exp/.venv/bin/python');dz=str(root.parent/'baseline/.artifacts/env/diarizen-gpu/bin/python')
def state():
    memory={s.split(':')[0]:int(s.split()[1])/1048576 for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith(('MemAvailable:','SwapFree:','SwapTotal:'))}
    pressure=float(Path('/proc/pressure/memory').read_text().splitlines()[1].split()[1].split('=')[1])
    return memory['MemAvailable'],pressure
def log(**obj):
    obj['time']=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
    with (run/'logs/recovery_queue.jsonl').open('a') as f:f.write(json.dumps(obj)+'\n')
child=None
def stop():
    if child is not None and child.poll() is None:
        os.killpg(child.pid,signal.SIGTERM)
        try:child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid,signal.SIGKILL);child.wait()
def execute(tag,cmd,heavy=False):
    global child
    mem,psi=state()
    if time.time()>=deadline:return
    if mem<(34 if heavy else 14) or psi>=1:
        log(job=tag,state='waiting_headroom',available_gib=mem,full_memory_psi10=psi)
        for _ in range(5):
            time.sleep(min(15,max(0,deadline-time.time())))
            if time.time()>=deadline:return
            mem,psi=state()
            if mem>=(34 if heavy else 14) and psi<1:break
        else:
            log(job=tag,state='deferred_headroom',available_gib=mem,full_memory_psi10=psi)
            return
    log(job=tag,state='started',argv=cmd,available_gib=mem)
    with (run/'logs'/('bounded_'+tag+'.log')).open('a') as f:
        child=subprocess.Popen(cmd,cwd=root,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        while child.poll() is None:
            time.sleep(3);mem,psi=state()
            if mem<10 or psi>=3 or time.time()>=deadline:
                log(job=tag,state='resource_or_deadline_stop',available_gib=mem,full_memory_psi10=psi);stop();break
        code=child.returncode
        log(job=tag,state='finished',return_code=code)
    child=None
    return code==0
def count(i,name):return len(list((result(i)/name).glob('*.json')))
def sql_count(i,source):
    import sqlite3
    path=result(i)/(source+'.sqlite')
    if not path.is_file():return 0
    with sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True) as db:return db.execute('select count(*) from records').fetchone()[0]
def high_dose_complete():
    import csv,sqlite3
    base=result(2)/'external'
    with (base/'blind_audio.csv').open() as f: expected=sum(1 for _ in csv.DictReader(f))
    dbpath=base/'features.sqlite'
    if not dbpath.is_file():return False
    with sqlite3.connect('file:'+str(dbpath)+'?mode=ro',uri=True) as db:
        return db.execute('select count(*) from features').fetchone()[0]==expected

def scheduled_extras():
    plan=run/'configs/extra_workers.json'
    if not plan.is_file():return
    for task in json.loads(plan.read_text()):
        if all((root/p).exists() for p in task['completion_files']):continue
        if not all((root/p).exists() for p in task.get('requires',[])):continue
        command=[{'eval':ev,'voice':ac,'diar':dz,'asr':asr,'python':sys.executable,'qwen':str(root/'llm-only/.venv/bin/python')}[task['environment']],'-u',task['script'],*task.get('args',[])]
        execute(task['name'],command,task.get('large_model',False))

def finish_meeting_panels():
    # Before spending the remaining budget on the larger grid, complete the
    # fixed comparisons and each realistic segmentation meeting already started.
    cfg=json.loads((run/'configs/complete_meeting_panels.json').read_text())
    exact=[str(root/'llm-only/.venv/bin/python'),'-u',script(3,'original_replay')]
    if sql_count(3,'original_replay')<cfg['initial_exact_records']:
        missing=cfg['initial_exact_records']-sql_count(3,'original_replay')
        execute('original_replay',exact+['--limit',str(missing)],True)
    if not (run/'checkpoints/primary_panels_complete.json').exists():
        execute('matched_30b',[sys.executable,'-u','common/evaluation/primary_panels.py'],True)
    if not (result(2)/'external/finite_dose_4b_ready.json').exists():
        execute('finite_dose_4b',[sys.executable,'-u',script(2,'high_dose_panel'),'--finite'])
    if not (result(9)/'ten_speaker_probe/oracle4b_ready.json').exists():
        execute('physical_oracle_text',[sys.executable,'-u','common/evaluation/language_batch.py','9','--model','4b-control','--keys-file',str(result(9)/'ten_speaker_probe/oracle_keys.json')])
        execute('score_physical_text',[ev,script(9,'target_transcript')])
    if count(12,'diarizen_predictions')<count(12,'diarizen'):
        execute('attribution',[ac,'-u',script(12,'attribute'),'diarizen'])
    while count(12,'diarizen')<47 and time.time()<deadline:
        n=count(12,'diarizen')
        execute('diarizen',[dz,'-u',script(12,'diarize'),'--limit',str(min(3,47-n))])
        if count(12,'diarizen_predictions')<count(12,'diarizen'):
            execute('attribution',[ac,'-u',script(12,'attribute'),'diarizen'])
        if n==count(12,'diarizen'):break
    if not (result(3)/'original_command_complete.json').is_file():
        execute('original_replay',exact+['--limit','902'],True)

def main():
    # The first cycle recovers incomplete light-weight outputs and closes the three-meeting ASR panel.
    if count(8,'audio_predictions')<len(json.loads((result(8)/'recordings.json').read_text())):execute('cross_audio',[ac,'-u',script(8,'audio')])
    if count(12,'asr')<47:execute('asr',[asr,'-u',script(12,'segment'),'asr'])
    panel=json.loads((result(12)/'language_panel.json').read_text())['meetings']
    missing=sum(not (result(12)/'diarizen'/(m+'.json')).exists() for m in panel)
    if missing:execute('diarizen_panel',[dz,'-u',script(12,'diarize'),'--limit',str(missing)])
    if (result(2)/'external/blind_audio.csv').is_file() and not high_dose_complete():
        execute('high_dose_audio',[ac,'-u',script(2,'external_audio')])
        execute('high_dose_score',[ev,script(2,'external_score')])
    if (run/'configs/complete_meeting_panels.json').exists():
        finish_meeting_panels()
    cycle=0
    while time.time()<deadline:
        cycle+=1
        scheduled_extras()
        execute('text_panel',[ev,script(12,'text_panel')])
        if count(12,'oracle_activity')<47:execute('oracle_activity',[ev,script(12,'oracle')])
        if any(count(12,m)>count(12,m+'_predictions') for m in ['oracle_activity','asr','diarizen','webrtc']):
            execute('attribution',[ac,'-u',script(12,'attribute'),'asr','diarizen','webrtc','oracle_activity'])
        # Complete shared-panel requests before expanding the single-study grid.
        shared=[sys.executable,'-u','common/evaluation/language_batch.py','8','2','1','12','9','--threads','2']
        aux_ok=execute('aux',shared+['--limit','125'],True)
        if not aux_ok or state()[0]<34:
            execute('aux_4b',shared+['--model','4b-control','--limit','125'])
        if sql_count(3,'30b')<9922:execute('30b',[sys.executable,'-u',script(3,'infer'),'--threads','2','--limit','100'],True)
        if count(12,'diarizen')<47:execute('diarizen',[dz,'-u',script(12,'diarize'),'--limit','10'])
        if count(12,'asr')<47:execute('asr',[asr,'-u',script(12,'segment'),'asr'])
        if sql_count(3,'4b-control')<9922:execute('4b',[sys.executable,'-u',script(3,'infer'),'--model','4b-control','--threads','2','--limit','80'])
        execute('oracle_top2',[ev,script(3,'oracle_candidates'),'--infer'],True)
        if time.time()>deadline:break
        log(state='cycle_checkpoint',cycle=cycle)
        time.sleep(10)
if __name__=='__main__':
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(0))
    try:main()
    finally:stop()
