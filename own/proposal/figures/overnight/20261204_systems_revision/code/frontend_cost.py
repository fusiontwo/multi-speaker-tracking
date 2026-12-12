"""Uncached full DiariZen runtime on one label-blind sampled official recording per duration tertile."""
from shared import *
import io,time,resource
import numpy as np,soundfile as sf,torch
art=ROOT.parent/'baseline/.artifacts';tree=art/'src/diarizen'
sys.path[:0]=[str(tree),str(tree/'pyannote-audio')]
from diarizen.pipelines.inference import DiariZenPipeline
from pyannote.audio.core.task import Problem,Resolution,Specifications
torch.set_num_threads(2);assert not torch.cuda.is_available()
cy=readj(src(14)/'endpoint_config.json');meta=[r for r in readj(src(12)/'recordings.json') if r['meeting_id'] in cy['official_eval_meetings']]
groups=np.array_split(sorted(meta,key=lambda r:r['end']-r['start']),3)
panel=[min(g,key=lambda r:rankkey('frontend',r['meeting_id'])) for g in groups];dst=RES/'frontend_cost';dst.mkdir(exist_ok=True)
if not (dst/'design.json').exists():writej(dst/'design.json',dict(selection='one hash-selected recording from each official post-enrollment duration tertile, no labels or timing used',meetings=[r['meeting_id'] for r in panel],threads=2,batch=2,uses_cache=False,trained_models=str(art/'models/diarizen-v2')))
if '--census' in sys.argv:
    panel=sorted(meta,key=lambda r:r['meeting_id'],reverse='--reverse' in sys.argv)
    if '--middle' in sys.argv:panel=panel[len(panel)//2:]+panel[:len(panel)//2]
    if '--reverse' not in sys.argv and '--middle' not in sys.argv:writej(dst/'census_design.json',dict(selection='every one of the 34 official recordings; identical raw frontend and CPU settings',meetings=[r['meeting_id'] for r in panel],threads=2,batch=2,uses_cache=False))
tm=time.perf_counter()
with torch.serialization.safe_globals([Problem,Resolution,Specifications,torch.torch_version.TorchVersion]):
    net=DiariZenPipeline(art/'models/diarizen-v2',str(art/'models/embedding/pytorch_model.bin'))
net._segmentation.batch_size=2;net._embedding_batch_size=2;model_load=time.perf_counter()-tm
def process(rec,warm=False):
    with sf.SoundFile(rec['channels'][0]) as f:
        f.seek(round(rec['start']*16000));x=f.read(16*16000 if warm else -1,dtype='float32')
    data=io.BytesIO();sf.write(data,x,16000,format='WAV',subtype='PCM_16');data.seek(0)
    ann=net(data,sess_name=rec['meeting_id'])
    tracks=[dict(a=max(rec['start'],rec['start']+s.start),b=min(rec['end'],rec['start']+s.end),speaker=str(who)) for s,_,who in ann.itertracks(yield_label=True)]
    return [t for t in tracks if t['b']>t['a']]
process(panel[0],warm=True)
if '--paired-pipeline' in sys.argv:
    import socket,subprocess,csv
    output=RES/'pipeline_wall';output.mkdir(exist_ok=True)
    parent,child=socket.socketpair()
    with (HERE/'logs/pipeline_worker.log').open('w') as log:
        worker=subprocess.Popen([str(ROOT/'acoustic-only/.venv/bin/python'),'-B',str(HERE/'code/online_identity_worker.py'),str(child.fileno())],pass_fds=(child.fileno(),),stdout=log,stderr=log)
        child.close();wire=parent.makefile('rwb')
        try:
            assert json.loads(wire.readline())['ready']
            for rec in panel:
                mid=rec['meeting_id']
                with (RES/'track_cost'/(mid+'.csv')).open() as f:old=list(csv.DictReader(f))
                for policy in sorted(['single_gate','dev_stopping'],key=lambda name:rankkey(mid,name)):
                    dest=output/(mid+'_'+policy+'.json')
                    if dest.exists():continue
                    t=time.perf_counter_ns();c=time.process_time_ns();tracks=process(rec)
                    wire.write((json.dumps(dict(rec=rec,tracks=tracks,method=policy))+'\n').encode());wire.flush()
                    resp=json.loads(wire.readline())
                    wall=(time.perf_counter_ns()-t)/1e9;cpu=(time.process_time_ns()-c)/1e9+resp.pop('worker_cpu_s')
                    expected=[v['prediction'] for v in old if v['method']==policy];same=resp['labels']==expected
                    writej(dest,dict(meeting_id=mid,method=policy,wall_s=wall,cpu_s=cpu,uem_s=rec['end']-rec['start'],identical_ids=same,**resp))
                    print('pipeline',mid,policy,wall,cpu,same,flush=True)
        finally:
            wire.close();parent.close();worker.wait(timeout=30)
    sys.exit(0)
for rec in panel:
    mid=rec['meeting_id'];target=dst/(mid+'.json')
    if target.exists():continue
    import fcntl
    lock_dir=HERE/'logs/frontend_locks';lock_dir.mkdir(exist_ok=True)
    lock=(lock_dir/(mid+'.lock')).open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close();continue
    if target.exists():
        lock.close();continue
    t=time.perf_counter_ns();c=time.process_time_ns();tracks=process(rec);cpu=(time.process_time_ns()-c)/1e9;wall=(time.perf_counter_ns()-t)/1e9
    original=readj(src(12)/'diarizen_native'/(mid+'.json'))
    def partitions(seq):
        groups={}
        for v in seq:groups.setdefault(v['speaker'],[]).append((round(v['a'],6),round(v['b'],6)))
        return sorted([sorted(v) for v in groups.values()])
    same=partitions(tracks)==partitions(original)
    writej(target,dict(meeting_id=mid,uem_s=rec['end']-rec['start'],tracks=len(tracks),exact_label_strings=tracks==original,identical_activity_up_to_track_renaming=same,raw=tracks,affinity=sorted(os.sched_getaffinity(0)),cpu_s=cpu,wall_s=wall,model_load_s=model_load,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    lock.close()
    print(mid,'matched',same,'cpu_s',cpu,'wall_s',wall,flush=True)
