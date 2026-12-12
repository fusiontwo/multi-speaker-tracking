"""Snapshot live progress and combine per-component receipts without moving input files."""
import csv,datetime,json,os,sqlite3
from pathlib import Path
root=Path(__file__).resolve().parents[2];rid=os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST');run=root/'runs'/rid
def out(i):return next((root/'experiments').glob(f'E{i:02}_*'))/'results'/rid
def sql(path,stmt):
    if not path.is_file():return []
    con=sqlite3.connect('file:'+str(path)+'?mode=ro',uri=True,timeout=10)
    try:return con.execute(stmt).fetchall()
    finally:con.close()
def size(path):return len(list(path.glob('*.json'))) if path.is_dir() else 0
now=datetime.datetime.now().astimezone().isoformat(timespec='seconds')
with (run/'experiment_status.csv').open() as f:rows=list(csv.DictReader(f))
data=dict(timestamp=now,run_id=rid,deadline=json.loads((run/'configs/plan.json').read_text())['deadline'],experiments=rows,counts={},jobs={},inference_progress={
'E03_Qwen30B':sql(out(3)/'30b.sqlite','select condition,count(*) from records group by condition'),
'E03_Qwen4B':sql(out(3)/'4b-control.sqlite','select condition,count(*) from records group by condition'),
'E03_Astra':size(out(3)/'astra_context'),'local_auxiliary':sql(run/'checkpoints/batch_30b.sqlite','select experiment,count(*) from jobs group by experiment'),
'E06_meetings':len(list((out(6)/'interventions').glob('*.jsonl'))),'E08_meetings':size(out(8)/'audio_predictions'),
'E12_meetings':{k:size(out(12)/k) for k in ['webrtc','asr','diarizen','oracle_activity','oracle_activity_predictions','webrtc_predictions','asr_predictions','diarizen_predictions']},
'E13_replay_windows':{p.name:size(p) for p in sorted((out(13)/'capture_predictions').glob('*')) if p.is_dir()},
'E14_benchmarked_windows':size(out(14)/'timings')})
data['inference_progress']['E02_external_features']=sql(out(2)/'external/features.sqlite','select count(*) from features')
data['inference_progress']['E06_stability_meetings']=len(list((out(6)/'stability').glob('*.csv')))
for field,idx,filename in [('E03_original_command',3,'original_replay.sqlite'),('E03_runtime_pairs',3,'runtime_audit.sqlite')]:
    path=out(idx)/filename
    table='audit' if filename=='runtime_audit.sqlite' else 'records'
    if path.is_file() and sql(path,"SELECT 1 FROM sqlite_master WHERE type='table' AND name='"+table+"'"):
        data['inference_progress'][field]=sql(path,'select count(*) from '+table)[0][0]
data['inference_progress']['E06_second_encoder_meetings']=len(list((out(6)/'wespeaker').glob('MTG_*.json')))
data['inference_progress']['E14_causal_meetings']=len(list((out(14)/'causal_channel_traces').glob('MTG_*.csv')))
data['inference_progress']['E01_coverage_text_ready']=(out(1)/'coverage_text_ready.json').is_file()
data['inference_progress']['E08_WOLF_manual_predictions']=(out(8)/'wolf_manual/predictions.csv').is_file()
data['inference_progress']['E09_WOLF12_coverage']=(out(9)/'wolf_twelve/coverage.csv').is_file()
data['inference_progress']['E09_WOLF12_predictions']=(out(9)/'wolf_twelve/inference_ready.json').is_file()
data['inference_progress']['E08_Earnings16_features']=len(list((out(8)/'earnings16/features').glob('*.npz')))
data['inference_progress']['E14_retained_core_meetings']=len(list((out(14)/'retained_core_traces').glob('*.csv')))
data['inference_progress']['local_auxiliary_4b']=sql(run/'checkpoints/batch_4b-control.sqlite','select experiment,count(*) from jobs group by experiment')
data['inference_progress']['E14_endpoint_meetings']=len(list((out(14)/'endpoint_traces').glob('MTG_*.csv')))
data['inference_progress']['E09_ten_probe_ASR']=size(out(9)/'ten_speaker_probe/asr')
data['inference_progress']['E09_ten_probe_audio']=(out(9)/'ten_speaker_probe/audio_predictions.csv').exists()
data['inference_progress']['E11_Astra_selection_and_diagnostics']=size(out(11)/'selective_astra/responses')
data['inference_progress']['E02_Astra_enrollment']=size(out(2)/'astra_dose/responses')
for key,path in [('E02_Qwen4Q_reference_panel',out(2)/'astra_dose/local_4b-control_complete.json'),
                 ('E02_external_finite_reference_panel',out(2)/'external/finite_dose_4b_ready.json'),
                 ('E03_and_external_30B_panels',run/'checkpoints/primary_panels_complete.json'),
                 ('E09_oracle_target_4b',out(9)/'ten_speaker_probe/oracle4b_ready.json')]:
    if path.exists():data['inference_progress'][key]=json.loads(path.read_text())
queue=run/'logs/recovery_queue.jsonl' 
if queue.exists():
    recent=queue.read_text().splitlines()
    if recent:data['jobs']['last_worker_event']=json.loads(recent[-1])
for row in rows:data['counts'][row['status']]=data['counts'].get(row['status'],0)+1
tmp=run/f'master_summary.{os.getpid()}.partial';tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n');tmp.replace(run/'master_summary.json')
print(json.dumps(data['inference_progress']))
