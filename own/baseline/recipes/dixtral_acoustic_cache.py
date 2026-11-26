"""Reuse a frozen audio encoder result only for a byte-identical four-question batch in this process."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from time import monotonic
from unittest.mock import patch

import torch
from transformers.modeling_outputs import BaseModelOutput
from utils.trainers import CustomTrainer


def signature(x):
    raw = x.detach().contiguous().view(torch.uint8).cpu().numpy()
    return dict(shape=list(x.shape), stride=list(x.stride()), dtype=str(x.dtype), device=str(x.device),
                sha256=hashlib.sha256(memoryview(raw)).hexdigest())


def main():
    output = Path(os.environ['EXPERIMENT_PATH'])
    mode = os.environ['DIXTRAL_AUDIO_CACHE']
    assert mode in ('verify', 'reuse')
    previous_key = previous_result = owner = None
    calls = []
    prediction = CustomTrainer.prediction_step

    def predict(trainer, *args, **kwargs):
        nonlocal previous_key, previous_result, owner
        tower = trainer.model.audio_tower
        assert not tower.training and type(tower).__name__ == 'DixtralEncoder'
        if owner is None:
            owner = tower
        assert owner is tower
        forward = tower.forward

        def encode(input_features, *, stno_mask):
            nonlocal previous_key, previous_result
            assert not torch.is_grad_enabled() and input_features.device.type == 'cuda'
            key = dict(features=signature(input_features), stno_mask=signature(stno_mask),
                       autocast=torch.is_autocast_enabled('cuda'), autocast_dtype=str(torch.get_autocast_dtype('cuda')))
            hit = key == previous_key
            raw_sha = None
            torch.cuda.synchronize()
            started = monotonic()
            if not hit or mode == 'verify':
                result = forward(input_features, stno_mask=stno_mask)
                assert list(result.keys()) == ['last_hidden_state']
                current = result.last_hidden_state.detach().cpu()
                if mode == 'verify':
                    raw_sha = signature(current)['sha256']
                if hit:
                    assert torch.equal(current, previous_result)
                else:
                    previous_key, previous_result = key, current
            if hit:
                result = BaseModelOutput(last_hidden_state=previous_result.to(input_features.device))
            torch.cuda.synchronize()
            calls.append(dict(key=key, cache_hit=hit, recomputed=not hit or mode=='verify',
                              raw_output_sha256=raw_sha, seconds=monotonic()-started))
            return result

        with patch.object(tower,'forward',encode):
            return prediction(trainer, *args, **kwargs)

    script = Path(sys.argv.pop(1)).resolve()
    sys.argv[0] = str(script)
    sys.path[0] = str(script.parent)
    with patch.object(CustomTrainer, 'prediction_step', predict):
        runpy.run_path(str(script),run_name='__main__')
    assert calls
    log = dict(mode=mode, python=sys.executable, implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               calls=calls)
    (output / 'qa-acoustic-cache.json').write_text(json.dumps(log,indent=2)+'\n')


if __name__ == '__main__':
    main()
