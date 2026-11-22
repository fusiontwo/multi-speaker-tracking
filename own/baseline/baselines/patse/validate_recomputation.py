"""Original full-size TIGER separator parity with dropout RNG restored."""
import json
from pathlib import Path
import torch
from evaluation.io import digest
from .tiger_backbone import load_backbone
from .model import checkpointed_tiger_separator


def main():
    torch.set_num_threads(2)
    torch.manual_seed(19)
    backbone, upstream = load_backbone('checkpoints/tiger', 'cpu')
    model = backbone.separator.train()
    x = torch.randn(1, model.nband, 128, 17, requires_grad=True)
    state = torch.get_rng_state()
    first = model(x)
    first.square().mean().backward()
    gradients = {name:p.grad.clone() for name,p in model.named_parameters() if p.grad is not None}
    input_gradient = x.grad.clone()
    model.zero_grad()
    x.grad = None
    torch.set_rng_state(state)
    second = checkpointed_tiger_separator(model, x)
    second.square().mean().backward()
    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(input_gradient, x.grad, rtol=0, atol=0)
    for name, parameter in model.named_parameters():
        if name in gradients:
            torch.testing.assert_close(gradients[name], parameter.grad, rtol=0, atol=0)
    result = dict(status='bitwise_forward_input_gradient_parameter_gradient_parity',
        parameter_gradient_tensors=len(gradients), input_shape=list(x.shape),
        dropout='original TIGER training-mode dropout, identical initial RNG and preserved recomputation RNG',
        source_sha256=digest(Path(__file__).with_name('model.py')), upstream=upstream)
    Path('results/logs/patse_checkpointing_parity.json').write_text(json.dumps(result, indent=2))
    print(result['status'])


if __name__ == '__main__':
    main()
