"""Observe CUDA stream and host time at the released sampler's iteration boundaries."""
from contextlib import contextmanager
import csv
import os
import subprocess
import time
from tempfile import TemporaryFile

import torch


@contextmanager
def measure_steps(sampler):
    namespace=sampler.separate.__func__.__globals__
    progress=namespace['tqdm']
    steps=sampler.nb_steps
    events=[torch.cuda.Event(enable_timing=True) for _ in range(steps+1)]
    times=[]
    data={}
    def observe(iterator,*args,**kwargs):
        assert isinstance(iterator,range) and iterator==range(steps)
        for index in progress(iterator,*args,**kwargs):
            events[index].record()
            times.append(time.perf_counter())
            yield index
        events[steps].record()
        times.append(time.perf_counter())
    with TemporaryFile(mode='w+t') as samples:
        monitor=subprocess.Popen(['nvidia-smi','--query-gpu=timestamp,index,utilization.gpu,memory.used',
                                  '--format=csv,noheader,nounits','--loop-ms=1000'],stdout=samples,stderr=subprocess.DEVNULL)
        namespace['tqdm']=observe
        try:
            yield data
        finally:
            namespace['tqdm']=progress
            monitor.terminate()
            monitor.wait(timeout=10)
        assert len(times)==steps+1
        events[-1].synchronize()
        samples.seek(0)
        telemetry=[dict(timestamp=r[0].strip(),gpu=int(r[1]),utilization_percent=int(r[2]),board_memory_MiB=int(r[3]))
                   for r in csv.reader(samples) if len(r)==4]
    data.update(pid=os.getpid(),steps=steps,
                cuda_stream_ms=[a.elapsed_time(b) for a,b in zip(events[:-1],events[1:],strict=True)],
                host_ms=[1000*(b-a) for a,b in zip(times[:-1],times[1:],strict=True)],
                gpu_samples=telemetry,scope='Adjacent CUDA events on the current stream include stream idle time. GPU telemetry is board-wide.')
