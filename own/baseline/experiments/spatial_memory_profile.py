"""Observed CuPy pool high-water memory for original spatial computation.

This is a separate isolated 90-second-window microbenchmark after cohort runs.
The hook observes every pool malloc/free event. It is neither sampled device
memory nor an assertion about allocations outside CuPy's default memory pool.
"""
from pathlib import Path
import json
import gc
import time
import numpy as np
from evaluation.io import load_audio,digest


def main():
    import cupy as cp
    from baselines.mca_dcf_ds.official_spatial import spatial_window
    from baselines.mca_dcf_ds.spatial_streaming import array_digest
    assert json.loads(Path('results/metrics/estimated_spatial_full/completion.json').read_text())['recordings']==60
    out=Path('results/metrics/estimated_spatial_full/memory_profile');out.mkdir(exist_ok=False)
    pool=cp.get_default_memory_pool()

    class Recorder(cp.cuda.MemoryHook):
        name='spatial_pool_high_water'

        def __init__(self):
            self.peak_used=pool.used_bytes();self.peak_reserved=pool.total_bytes();self.events=0

        def observe(self):
            self.peak_used=max(self.peak_used,pool.used_bytes())
            self.peak_reserved=max(self.peak_reserved,pool.total_bytes());self.events+=1

        def malloc_postprocess(self,**kwargs):self.observe()

        def free_postprocess(self,**kwargs):self.observe()

    # Known-allocation test validates that the counter catches transient peaks.
    pool.free_all_blocks();initial=pool.used_bytes();hook=Recorder()
    with hook:
        a=cp.empty(2**24,dtype=cp.float64);b=cp.empty(2**23,dtype=cp.float64)
        expected=initial+a.nbytes+b.nbytes
        del a,b;gc.collect()
    assert hook.peak_used==expected
    test=dict(expected_bytes=expected,observed_peak_bytes=hook.peak_used,events=hook.events)
    pool.free_all_blocks()
    entries=json.loads(Path('results/metrics/estimated_spatial_full/plan.json').read_text())
    selected=[next(e for e in entries if e['split']=='dev' and e['estimated_count']==n) for n in [8,9]]
    (out/'protocol.json').write_text(json.dumps(dict(selection='First development recording for each estimated count8/9, independent of outcome',
        seconds=90,channels=list(range(7)),repetitions=3,seed=2026,
        scope='Exact observed default-CuPy-pool allocation peak; excludes driver/context/cuBLAS allocations outside that pool; no extrapolation to full-pipeline peak',
        source_hashes={p:digest(p) for p in [__file__,'baselines/mca_dcf_ds/official_spatial.py']},selected=selected),indent=2))
    results=[]
    for entry in selected:
        fullrun=json.loads((Path('results/metrics/estimated_spatial_full')/entry['split']/f'{entry["index"]:03d}'/'run.json').read_text())
        item=entry['input'];wave,sr=load_audio({'audio_paths':[item['audio_path']]},0,90)
        prior=json.loads(Path(entry['prior']).read_text())['segments'];speakers=sorted({str(x['speaker']) for x in prior})
        activity=np.zeros((len(speakers),len(wave)),bool)
        for u in prior:
            a=max(0,round(u['start']*sr));b=min(len(wave),round(u['end']*sr))
            if b>a:activity[speakers.index(str(u['speaker'])),a:b]=True
        reference=None;trials=[]
        for k in range(3):
            np.random.seed(2026);cp.random.seed(2026);gc.collect()
            cp.cuda.Stream.null.synchronize();hook=Recorder();begin=time.perf_counter()
            with hook:masks,info=spatial_window(wave,activity)
            cp.cuda.Stream.null.synchronize();seconds=time.perf_counter()-begin
            if reference is None:reference=masks.copy()
            np.testing.assert_allclose(masks,reference,atol=1e-10,rtol=1e-10)
            raw_sha=array_digest(masks)
            assert raw_sha==fullrun['windows'][0]['raw_mask_sha256'],'Fresh process output differs from original batch'
            trials.append(dict(repetition=k,peak_cupy_pool_allocated_bytes=hook.peak_used,
                peak_cupy_pool_reserved_bytes=hook.peak_reserved,pool_event_count=hook.events,
                wall_seconds=seconds,synchronized_compute_seconds=info['seconds'],
                maximum_output_difference=float(np.max(np.abs(masks-reference))),raw_output_sha256=raw_sha,
                original_batch_raw_bytes_equal=True))
            del masks
        results.append(dict(session=item['session'],estimated_speakers=len(speakers),
            samples=len(wave),sample_rate=sr,physical_channels=list(range(7)),
            activity_source_sha256=digest(entry['prior']),trials=trials))
        del reference
    result=dict(counter_test=test,profiles=results,cupy_version=cp.__version__,
        protocol_sha256=digest(out/'protocol.json'),
        interpretation='Allocator high-water measurement on two fixed real windows; not entire-device peak, full-run peak, FLOPs or deployed end-to-end latency.')
    (out/'summary.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
