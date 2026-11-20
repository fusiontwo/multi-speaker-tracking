"""Resource trace for a command. GPU utilization is sampled, not kernel-time accounting."""
import argparse
import resource
import subprocess
import time
import psutil
from .common import dump,provenance

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);p.add_argument('command',nargs=argparse.REMAINDER);a=p.parse_args()
    before=resource.getrusage(resource.RUSAGE_CHILDREN);t=time.perf_counter();proc=subprocess.Popen(a.command);samples=[]
    while proc.poll() is None:
        sample=dict(seconds=time.perf_counter()-t)
        try:
            family=[psutil.Process(proc.pid)]+psutil.Process(proc.pid).children(recursive=True)
            sample['rss_bytes']=sum(s.memory_info().rss for s in family)
            sample['cpu_seconds']=sum(s.cpu_times().user+s.cpu_times().system for s in family)
        except psutil.Error: pass
        g=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=5)
        if g.returncode==0:sample['gpu_memory_mib'],sample['gpu_utilization_percent']=[float(v) for v in g.stdout.strip().split(',')]
        samples.append(sample);time.sleep(.5)
    code=proc.wait();after=resource.getrusage(resource.RUSAGE_CHILDREN)
    dump(a.output,dict(provenance=provenance({'command':a.command}),exit_code=code,wall_seconds=time.perf_counter()-t,
        child_cpu_user_seconds=after.ru_utime-before.ru_utime,child_cpu_system_seconds=after.ru_stime-before.ru_stime,
        peak_rss_bytes=max([s.get('rss_bytes',0) for s in samples],default=0),
        peak_device_vram_mib=max([s.get('gpu_memory_mib',0) for s in samples],default=0),samples=samples,
        caveat='Device-wide GPU trace includes any other GPU process; CPU children includes nvidia-smi sampler. No GPU kernel-time measurement.'))
    raise SystemExit(code)

if __name__=='__main__':main()
