"""Run the author's QA evaluator with frozen decoder blocks staged from RAM to the same CUDA device."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import torch
from accelerate import cpu_offload
from transformers import PreTrainedModel

from utils.trainers import CustomTrainer


def main():
    out = Path(os.environ['EXPERIMENT_PATH'])
    fraction = float(os.environ['DIXTRAL_CUDA_MEMORY_FRACTION'])
    assert torch.cuda.is_available() and 0 < fraction <= 1
    torch.cuda.set_per_process_memory_fraction(fraction)
    original_to = PreTrainedModel.to
    original_step = CustomTrainer.prediction_step
    target_device = torch.device('cuda', torch.cuda.current_device())
    all_layers = []
    audio_layers = []
    batches = []
    movements = []
    owner = None
    offload = os.environ['DIXTRAL_DECODER_PLACEMENT'] == 'staged'
    assert offload or os.environ['DIXTRAL_DECODER_PLACEMENT'] == 'native-control'

    def place(model, *args, **kwargs):
        nonlocal owner
        if not offload or type(model).__name__ != 'DixtralForConditionalGeneration':
            return original_to(model, *args, **kwargs)
        device, dtype, nonblocking, memory_format = torch._C._nn._parse_to(*args, **kwargs)
        if device is None or device.type != 'cuda':
            assert owner is None
            return original_to(model, *args, **kwargs)
        assert device.index in (None, target_device.index) and dtype in (None, torch.bfloat16)
        assert memory_format is None and not nonblocking
        movements.append([str(device),str(dtype)])
        if owner is not None:
            assert model is owner
            return model
        owner = model
        assert all(p.device.type == 'cpu' and p.dtype == torch.bfloat16 for p in model.parameters())
        # Trainer explicitly converts the whole model, including floating buffers, to BF16 for evaluation.
        original_to(model, dtype=torch.bfloat16)
        all_layers.extend(model.language_model.model.layers)
        assert len(all_layers) == model.config.text_config.num_hidden_layers == 30
        audio_layers.extend(model.audio_tower.layers)
        assert len(audio_layers) == model.config.audio_config.num_hidden_layers == 32
        input_embedding = model.get_input_embeddings()
        output_head = model.get_output_embeddings()
        assert input_embedding.weight.data_ptr() != output_head.weight.data_ptr() and not hasattr(model,"ctc_lm_head")
        staged = set(all_layers + audio_layers + [input_embedding, output_head])

        def move(module):
            if module in staged:
                cpu_offload(module, execution_device=target_device, offload_buffers=True,
                            preload_module_classes=[type(module).__name__])
                return
            for child in module.children():
                move(child)
            module._apply(lambda t: t.to(target_device), recurse=False)

        move(model)
        return model

    def predict(trainer, *args, **kwargs):
        result = original_step(trainer, *args, **kwargs)
        _, tokens, labels = result
        for tensor in (tokens, labels):
            assert tensor.device.type == 'cuda' and tensor.dtype == torch.long
        batches.append({name: {'shape': list(array.shape), 'sha256': hashlib.sha256(
            array.detach().cpu().contiguous().numpy().tobytes()).hexdigest()}
            for name,array in [('tokens',tokens),('labels',labels)]})
        return result

    script = Path(sys.argv.pop(1)).resolve()
    sys.argv[0] = str(script)
    sys.path[0] = str(script.parent)
    try:
        with patch.object(PreTrainedModel,'to',place), patch.object(CustomTrainer,'prediction_step',predict):
            runpy.run_path(str(script),run_name='__main__')
        assert batches and (not offload or movements[-1][1] == 'torch.bfloat16')
    finally:
        data = dict(python=sys.executable,placement=os.environ['DIXTRAL_DECODER_PLACEMENT'],
                    allocator_fraction=fraction,decoder_blocks=len(all_layers),audio_blocks=len(audio_layers),device=str(target_device),
                    implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    torch_version=torch.__version__,model_device_transfers=movements,batches=batches,
                    peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
        (out/'decoder-placement.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__ == '__main__':
    main()
