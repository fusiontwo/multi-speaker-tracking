"""Profile original PhaseCoder forwards at three physical channel counts against saved native heads."""
from pathlib import Path
import sys
import time

import jax
import numpy as np

from evaluation.io import digest
from experiments.rsl_channel_subsets import CFG, GEOM, HEADS, OUT, ROOT, inventory, read, samples
from scripts.serial_experiments import save


def main():
    sys.path.insert(0,str(Path('vendor/phasecoder').resolve()))
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    from phasecoder_jax import checkpoint_utils,phasecoder_model,utils
    first=read(OUT/'first.json')
    key,sha=next(iter(first['receipts'].items()))
    folder=OUT/key;rec=read(folder/'complete.json')
    if digest(folder/'complete.json')!=sha:raise ValueError('Different original subset outputs')
    source=next(r for r in inventory() if Path(r['path']).stem==key)
    cfg=read(CFG);full=read(ROOT/key/'complete.json')
    pcm=samples(source,full['microphone_columns'])
    frames=pcm[:full['frames']*cfg['frame_samples']].reshape(-1,cfg['frame_samples'],4)
    layout=np.asarray(read(GEOM/'protocol.json')['physical_xyz_m'],dtype=np.float32)
    weights,n_tensors=load_published_ocdbt('vendor/phasecoder/checkpoints/v1')
    if n_tensors!=95:raise ValueError('Incomplete model')
    def forward(wave,geometry):
        return checkpoint_utils.eval_step(weights,utils.get_mag_phase_features(wave),geometry)
    rows=[]
    for label in ['12','123','1234']:
        file=folder/(label+'.npz')
        if digest(file)!=rec['outputs'][file.name]:raise ValueError('Changed control predictions')
        indices=[int(c)-1 for c in label]
        with np.load(file) as z:
            selected=z['frames'][:16]
            reference={name:z[name][:16] for name in HEADS}
        array=np.ascontiguousarray(frames[selected][:,:,indices])
        geometry=phasecoder_model.arbitrary_mic_geometry_embeddings(layout[indices])
        for batch in [1,16]:
            x=array[:batch]
            compiled=jax.jit(forward).lower(x,geometry).compile()
            # First call synchronizes and warms the compiled executable before measuring.
            pred=jax.block_until_ready(compiled(x,geometry))
            deltas={h:float(np.max(np.abs(np.asarray(v)-reference[h][:batch]))) for h,v in zip(HEADS,pred,strict=True)}
            if max(deltas.values())>1e-4:raise ValueError(f'Profile does not reproduce saved heads: {deltas}')
            measured=[]
            for _ in range(7):
                start=time.perf_counter()
                jax.block_until_ready(compiled(x,geometry))
                measured.append(time.perf_counter()-start)
            cost=compiled.cost_analysis()
            if isinstance(cost,list):
                if len(cost)!=1:raise ValueError('Unexpected executable partitions')
                cost=cost[0]
            peak=compiled.memory_analysis()
            rows.append(dict(subset=label,channels=len(indices),batch=batch,frame_indices=selected[:batch].tolist(),
                XLA_flops=float(cost['flops']),temporary_bytes=int(peak.temp_size_in_bytes),warm_seconds=measured,
                median_ms_per_frame=1000*np.median(measured)/batch,backend=jax.default_backend(),full_head_max_abs=deltas))
    save(OUT/'native_compute.json',dict(rows=rows,source_recording=key,source_sha256=source['sha256'],
        first_receipt_sha256=digest(OUT/'first.json'),code_sha256=digest(__file__),jax=jax.__version__,
        scope='XLA compiler FLOP and temporary-buffer estimates for the released feature extractor and encoder/heads. '
              'Warm synchronized CPU execution, seven repeats, during concurrent bounded host jobs. Excludes resampling, VAD, compilation, storage, '
              'speaker separation and ASR. CPU temporary buffers cannot supply a peak GPU memory measurement.'))


if __name__=='__main__':
    main()
