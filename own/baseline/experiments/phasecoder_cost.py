"""Isolated CPU timing and XLA HLO operation estimates for original PhaseCoder."""
from pathlib import Path
import json,sys,time
import numpy as np
from evaluation.locata import load_recording
from evaluation.io import digest
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'vendor/phasecoder'))


def main():
    import jax,jax.numpy as jnp
    from phasecoder_jax import checkpoint_utils,phasecoder_model,utils
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    model,n=load_published_ocdbt(ROOT/'vendor/phasecoder/checkpoints/v1')
    windows,xyz,_,_=load_recording('data_external/locata/dev/task1/recording1/benchmark2',list(range(8)))
    audio=jnp.asarray(windows[6:7]);mic=jnp.asarray(phasecoder_model.arbitrary_mic_geometry_embeddings(xyz))[None]
    feature_fn=jax.jit(utils.get_mag_phase_features)
    features=feature_fn(audio);features.block_until_ready()
    feature_cost=feature_fn.lower(audio).cost_analysis()
    model_cost=checkpoint_utils._eval_step_jitted.lower(model,features,mic).cost_analysis()
    def measure(fn):
        samples=[]
        for _ in range(20):
            start=time.perf_counter();result=fn();jax.block_until_ready(result);samples.append(time.perf_counter()-start)
        return dict(repeats=len(samples),seconds=samples,median_seconds=float(np.median(samples)),
            mean_seconds=float(np.mean(samples)),p95_seconds=float(np.quantile(samples,.95)))
    checkpoint_utils.eval_step(model,features,mic)[0].block_until_ready()
    result=dict(status='measured_original_model_CPU_microbenchmark_and_XLA_HLO_estimate',
        source_audio='LOCATA dev task1 recording1, samples72000:84000 (48kHz), first8 channels',
        real_audio_seconds=.25,batch_size=1,loaded_leaves=n,devices=[str(d) for d in jax.devices()],
        features=measure(lambda:feature_fn(audio)),
        model=measure(lambda:checkpoint_utils.eval_step(model,features,mic)),
        features_plus_model=measure(lambda:checkpoint_utils.eval_step(model,feature_fn(audio),mic)),
        feature_HLO=feature_cost,model_HLO=model_cost,GPU_peak_memory_bytes=None,
        FLOPs_scope='XLA HLO cost analysis is a compiler estimate of model/feature operations, not hardware FLOPs; FFT estimates may be omitted by XLA; I/O, resampling and evaluation excluded',
        timing_scope='Warm synchronized CPU batch1 microbenchmark; not recording-level or full-pipeline latency/RTF; no competing project job launched during measurement',
        source_sha256=digest(__file__))
    Path('results/metrics/phasecoder_locata/cost_microbenchmark.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))


if __name__=='__main__':main()
