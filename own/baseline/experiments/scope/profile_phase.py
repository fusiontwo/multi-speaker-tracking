"""Compile the official JAX feature/encoder graph at the execution batch size."""
import jax
from flax import nnx
from baselines.phasecoder.extractor import PhaseCoderExtractor
from .common import *

def main():
    model=PhaseCoderExtractor()
    x=np.zeros((8,4000,6),'float32')
    xyz=np.array(read('results/metrics/phasecoder_probe_all_dev/geometry.json')['positions_m'])[1:]
    geom=model._geometry(xyz);graph,state=nnx.split(model.model)
    def execute(state,x,g):
        return nnx.merge(graph,state)(model._features(x),g.reshape(1,6,-1),train=False)
    stats=jax.jit(execute).lower(state,x,geom).cost_analysis()
    save(ROOT/'flops_phase.json',dict(batch=8,windows_per_block=40,forward_flops=stats['flops'],estimated_block_flops=5*stats['flops'],scope='XLA cost analysis of 8 x 250 ms features and encoder, six microphones. Excludes host IPD, SCM and pre-processing.'))
if __name__=='__main__':main()
