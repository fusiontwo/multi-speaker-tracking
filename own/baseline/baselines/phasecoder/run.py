"""Official JAX/NNX PhaseCoder checkpoint inference with auditable geometry."""
from pathlib import Path
import argparse,json,sys,time,hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT/'vendor/phasecoder'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--input');p.add_argument('--geometry');p.add_argument('--smoke',action='store_true');p.add_argument('--output',default='results/logs/phasecoder_smoke.json');a=p.parse_args()
    import jax
    from phasecoder_jax import checkpoint_utils,phasecoder_model,utils
    if a.smoke:
        # Exact geometry fixture from upstream README; no local dataset geometry is fabricated.
        xyz=np.array([[.0243,.0243,.0241],[.0243,-.0243,-.0241],[-.0243,.0243,-.0241],[-.0243,-.0243,.0241]])
        audio=np.random.default_rng(2026).standard_normal((1,4000,4)).astype('float32')*.01
        geometry_source='upstream README STARSS23 tetrahedral example; synthetic test input only'
    else:
        if not a.input or not a.geometry:raise ValueError('Audio and documented ordered microphone coordinates required')
        import soundfile as sf
        data,sr=sf.read(a.input,dtype='float32',always_2d=True)
        if sr!=16000:raise ValueError('Expected 16000 Hz, no implicit resampling')
        g=json.loads(Path(a.geometry).read_text());geometry_source=g['source'];xyz=np.asarray(g['positions_m'],dtype=float)
        if xyz.shape!=(data.shape[1],3) or not geometry_source:raise ValueError('Ordered geometry/source mismatch')
        audio=data[None]
    from .checkpoint_compat import load_published_ocdbt
    model,loaded_leaves=load_published_ocdbt(ROOT/'vendor/phasecoder/checkpoints/v1')
    mic=phasecoder_model.arbitrary_mic_geometry_embeddings(xyz)
    start=time.perf_counter();features=utils.get_mag_phase_features(audio)
    outputs=checkpoint_utils.eval_step(model,features,mic);outputs=[np.asarray(v) for v in outputs];elapsed=time.perf_counter()-start
    if not all(np.isfinite(v).all() for v in outputs):raise ValueError('Nonfinite outputs')
    start=time.perf_counter();second=checkpoint_utils.eval_step(model,features,mic);[np.asarray(v) for v in second];warm=time.perf_counter()-start
    h=hashlib.sha256()
    for f in sorted((ROOT/'vendor/phasecoder/checkpoints/v1').rglob('*')):
        if f.is_file():h.update(str(f.relative_to(ROOT/'vendor/phasecoder/checkpoints/v1')).encode());h.update(f.read_bytes())
    result=dict(status='pretrained_synthetic_smoke_only' if a.smoke else 'completed',seed=2026,devices=[str(d) for d in jax.devices()],
        audio_shape=list(audio.shape),feature_shape=list(features.shape),output_shapes=[list(v.shape) for v in outputs],
        first_call_seconds=elapsed,warm_model_seconds=warm,geometry_source=geometry_source,checkpoint_tree_sha256=h.hexdigest(),
        upstream_commit='7db2e47c4653041d5a526236f6f61e44debf3efa',doa_error=None,
        loaded_checkpoint_leaves=loaded_leaves,loader='strict OCDBT array compatibility loader; no architecture or weight changes',
        note='No labeled real localization ground truth evaluated; output arrays retain all probabilities and embeddings.')
    out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2))
    np.savez_compressed(out.with_suffix('.npz'),azimuth=outputs[0],distance=outputs[1],elevation=outputs[2],embeddings=outputs[3]);print(json.dumps(result,indent=2))
if __name__=='__main__':main()
