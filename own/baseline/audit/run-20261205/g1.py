from pathlib import Path
import json,sys,os,shutil,subprocess,tempfile
root=Path.cwd()
sys.path.insert(0,str(root/'audit/dicow-direct-20261203'))
import direct as d
import batch
out=d.ROOT/'outputs/dicow-nsf-b-token-recovery'
last=json.loads((out/'tokens/00385.json').read_bytes())
prev=Path(last['raw_run'])
work=Path(tempfile.mkdtemp(prefix='decode-',dir=out))
runtime=json.loads((prev/'runtime.json').read_bytes())
argv=json.loads((prev/'command.json').read_bytes())
env=d.environment(Path(runtime['source']),'b',work)
estimate=batch.read(Path(batch.__file__).with_name('resources.json'))
budget=batch.disk_budget('nsf','diar',estimate)
budget['cache']=256*batch.MiB
try:
    batch.budget_check(shutil.disk_usage(out).free,batch.available_ram(),budget,'diar')
    gpu=batch.gpu_info(0,clients=True)
    batch.check_gpu(gpu,'diar')
except batch.Deferred as exc:
    print(str(exc), flush=True)
    raise SystemExit(75)
assert gpu['uuid']==runtime['gpu_uuid']
env.update(CUDA_VISIBLE_DEVICES=gpu['uuid'],DICOW_BATCH_CHECKPOINTS=str(out/'tokens'))
rt=batch.runtime_cuda(argv[0],env)
assert all(runtime[k]==v for k,v in rt.items())
argv[1]=str(root/'audit/run-20261205/dicow_tail.py')
d.write(work/'runtime.json',runtime)
d.write(work/'command.json',argv)
d.write(work/'resume-provenance.json',dict(prefix=386,source=str(prev),adapter=argv[1],adapter_sha256=d.sha(argv[1])))
(root/'audit/run-20261205/g1-work.path').write_text(str(work))
with batch.worker_scratch(work) as scratch,(work/'decode.log').open('w') as log:
    env['TMPDIR']=scratch
    subprocess.run(argv,cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
(work/'native-finished').touch()
