"""Native XLA program cost, live timings and output parity on a verified four-microphone RSL frame."""
import json
from pathlib import Path
import sys
import time

import jax
import numpy as np
from scipy.signal import resample_poly
import soundfile as sf
from evaluation.io import digest


def main():
    sys.path.insert(0,str(Path('vendor/phasecoder').resolve()))
    from phasecoder_jax import checkpoint_utils,phasecoder_model,utils
    from baselines.phasecoder.checkpoint_compat import load_published_ocdbt
    m=Path('results/metrics')
    first=next(iter(sorted((m/'phasecoder_rsl').glob('*/run.json'))))
    source=json.loads(first.read_text())
    wav=next(Path('data_external/rsl2019').rglob(first.parent.name+'.wav'))
    if digest(wav) not in source.values():raise ValueError('Unexpected source PCM identity')
    x,sr=sf.read(wav,always_2d=True,dtype='float32')
    if sr!=48000 or x.shape[1]!=4:raise ValueError('Expected a native four-channel recording')
    x=resample_poly(x,1,3,axis=0)[:4000][None].astype('float32')
    model,leaves=load_published_ocdbt('vendor/phasecoder/checkpoints/v1')
    board=json.loads((m/'respeaker_geometry/protocol.json').read_text())
    geometry=phasecoder_model.arbitrary_mic_geometry_embeddings(np.asarray(board['physical_xyz_m'],dtype='float32'))
    def forward(wave):return checkpoint_utils.eval_step(model,utils.get_mag_phase_features(wave),geometry)
    gold=[np.asarray(a) for a in forward(x)]
    lowered=jax.jit(forward).lower(x)
    native=lowered.compile()
    costs=native.cost_analysis()
    times=[]
    for _ in range(5):
        tick=time.perf_counter()
        pred=jax.block_until_ready(native(x))
        times.append(time.perf_counter()-tick)
    max_error=max(np.max(abs(np.asarray(a)-b)) for a,b in zip(pred,gold))
    if max_error>1e-4:raise ValueError('Profiling changed official inference')
    peak=native.memory_analysis()
    output=dict(component='phasecoder',backend=jax.default_backend(),jax=jax.__version__,checkpoint_leaves=leaves,
        samples=4000,channels=4,sample_rate=16000,source_wav_sha256=digest(wav),measured_layout_sha256=digest(m/'respeaker_geometry/protocol.json'),
        compiled_cost=costs,compiled_memory_estimate={k:getattr(peak,k) for k in ['argument_size_in_bytes','output_size_in_bytes','temp_size_in_bytes']},
        times_seconds=times,median_RTF=np.median(times)/.25,original_max_abs_difference=float(max_error),
        source_sha256=digest(__file__),scope='JAX XLA backend cost estimates for feature extraction, embedding and three heads. Five warm actual times exclude resampling, VAD, filesystem and compilation. Compiler memory estimates concern temporary buffers, not peak GPU memory. Coordinate embeddings are precomputed.')
    dest=m/'native_compute';dest.mkdir(exist_ok=True)
    (dest/'phasecoder_xla.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
