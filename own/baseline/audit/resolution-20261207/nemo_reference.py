"""Replay the first two divergent modules from retained tensors against FP64 CPU arithmetic."""
import hashlib
import io
import json
from pathlib import Path
import tarfile
import torch

HERE = Path(__file__).resolve().parent
TRACE = HERE.parent / 'final-20261206/nemo'


def get_array(path):
    import numpy as np
    return torch.from_numpy(np.load(path))


def rounded(value):
    return value.to(torch.bfloat16).double()


def compare(truth, observations):
    return {s: dict(different=int((obs != truth).sum()), max_abs=float((obs-truth).abs().max()),
                    rms=float((obs-truth).square().mean().sqrt())) for s,obs in observations.items()}


def main():
    torch.set_num_threads(1)
    archive = HERE.parents[1] / '.artifacts/models/nemotron/Nemotron-3-Diarization.nemo'
    with tarfile.open(archive) as tar:
        with tar.extractfile('model_weights.ckpt') as f:
            state = torch.load(io.BytesIO(f.read()), weights_only=True, map_location='cpu')
    ref = json.loads((TRACE/'linear/A/weights.json').read_bytes())
    def parameter(key):
        value = state['encoder.layers.0.ffn.net.3.'+key].float()
        assert hashlib.sha256(value.contiguous().numpy().tobytes()).hexdigest() == ref[key]['sha256']
        return value.double()
    weight, bias = parameter('weight'), parameter('bias')
    results = {}
    for name, folder in [('gelu', TRACE), ('linear', TRACE/'linear')]:
        directory = {s: folder/s/('numeric' if name == 'gelu' else '') for s in 'AB'}
        x = get_array(directory['A']/'inputs.npy')
        assert torch.equal(x, get_array(directory['B']/'inputs.npy')) and torch.equal(x,rounded(x))
        outputs = {s:get_array(d/'output.npy') for s,d in directory.items()}
        if name == 'gelu':
            # erfc avoids catastrophic cancellation in the exact GELU negative tail.
            exact = .5*x*torch.erfc(-x/(2**.5))
            forms = dict(exact=exact, fp32_erf=.5*x.float()*(1+torch.erf(x.float()/(2**.5))),
                         tanh=torch.nn.functional.gelu(x,approximate='tanh'))
        else:
            exact = x @ weight.T + bias
            dot = x @ rounded(weight).T
            forms = dict(model_fp32_weights=exact, autocast_fused_bias=dot+rounded(bias),
                         autocast_separate_bias=rounded(dot)+rounded(bias))
        results[name] = dict(values=x.numel() if name=='gelu' else outputs['A'].numel(),
            versus_fp64=compare(exact,outputs), versus_rounded={k:compare(rounded(v),outputs) for k,v in forms.items()})
    print(json.dumps(results,indent=2))


if __name__=='__main__':
    main()
