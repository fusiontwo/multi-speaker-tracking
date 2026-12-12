"""Move frozen audio encoder blocks to CUDA for their native forward and retain the language model there."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import torch
from transformers import PreTrainedModel
from utils.trainers import CustomTrainer


def fingerprint(tensor):
    assert tensor.device.type=='cuda' and tensor.dtype==torch.long
    value=tensor.detach().cpu().contiguous().numpy()
    return dict(shape=list(value.shape),sha256=hashlib.sha256(value.tobytes()).hexdigest())


def main():
    assert torch.cuda.is_available() and not os.environ.get('DIXTRAL_DECODER_PLACEMENT')
    output=Path(os.environ['EXPERIMENT_PATH'])
    move=PreTrainedModel.to
    step=CustomTrainer.prediction_step
    device=torch.device('cuda',torch.cuda.current_device())
    layers=[]
    calls=[]
    batches=[]
    owner=None

    def to_cuda_before(module, args):
        assert all(p.device.type=='cpu' and p.dtype==torch.bfloat16 for p in module.parameters())
        module.to(device)

    def to_cpu_after(module, args, result):
        module.to('cpu')

    def place(model,*args,**kwargs):
        nonlocal owner
        result=move(model,*args,**kwargs)
        if type(model).__name__!='DixtralForConditionalGeneration':
            return result
        if model.get_input_embeddings().weight.device.type!='cuda':
            return result
        assert model.get_input_embeddings().weight.dtype==torch.bfloat16
        if owner is None:
            owner=model
            layers.extend(model.audio_tower.layers)
            assert len(layers)==model.config.audio_config.num_hidden_layers==32
            for layer in layers:
                layer.register_forward_pre_hook(to_cuda_before)
                layer.register_forward_hook(to_cpu_after,always_call=True)
            def audio_finished(module, args, output):
                assert all(next(layer.parameters()).device.type=='cpu' for layer in layers)
                calls.append(torch.cuda.memory_allocated())
            model.audio_tower.register_forward_hook(audio_finished)
        assert owner is model
        for layer in layers:
            layer.to('cpu')
        assert all(p.device==device for p in model.language_model.parameters())
        return result

    def predict(trainer,*args,**kwargs):
        previous=len(calls)
        result=step(trainer,*args,**kwargs)
        _,tokens,labels=result
        assert len(calls)>previous and all(next(layer.parameters()).device.type=='cpu' for layer in layers)
        batches.append(dict(tokens=fingerprint(tokens),labels=fingerprint(labels),audio_calls=len(calls)-previous))
        return result

    script=Path(sys.argv.pop(1)).resolve()
    sys.argv[0]=str(script)
    sys.path[0]=str(script.parent)
    try:
        with patch.object(PreTrainedModel,'to',place),patch.object(CustomTrainer,'prediction_step',predict):
            runpy.run_path(str(script),run_name='__main__')
        assert batches
    finally:
        receipt=dict(environment=sys.executable,implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     encoder_blocks=len(layers),decoder_blocks_staged=0,torch_version=torch.__version__,batches=batches,
                     allocated_after_audio_bytes=calls,peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     peak_reserved_bytes=torch.cuda.max_memory_reserved())
        pending=output/'audio-block-placement.pending'
        pending.write_text(json.dumps(receipt,indent=2)+'\n')
        pending.replace(output/'audio-block-placement.json')


if __name__=='__main__':
    main()
