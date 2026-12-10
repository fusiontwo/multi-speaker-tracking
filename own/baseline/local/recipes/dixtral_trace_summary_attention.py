"""Observe the first Llama attention and greedy decisions for a two-batch raw QA control."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

import torch
from torch.nn import functional as F
from utils.trainers import CustomTrainer


def digest(tensor):
    value = tensor.detach().cpu().contiguous().view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(value)).hexdigest()


def main():
    folder = Path(os.environ['EXPERIMENT_PATH'])
    subset = json.loads((folder/'subset.json').read_bytes())
    assert (subset['start'], subset['end'], subset['batch_size']) == (0, 8, 4)
    assert subset.get('batch_starts', [0, 4]) == [0, 4]
    predict = CustomTrainer.prediction_step
    batches = []

    def trace_batch(trainer, *args, **kwargs):
        attention = trainer.model.language_model.model.layers[0].self_attn
        assert attention.config._attn_implementation == 'sdpa' and not attention.training
        trace = dict(attention_implementation=attention.config._attn_implementation, steps=[])
        sdpa = F.scaled_dot_product_attention
        prefill_attention = False

        def on_attention_enter(module, pos, named):
            nonlocal prefill_attention
            hidden = named['hidden_states']
            prefill_attention = hidden.shape[1] > 1
            if prefill_attention:
                assert 'layer_input' not in trace and tuple(hidden.shape[:2]) == (4, 4936)
                trace['layer_input'] = digest(hidden[0])
                trace['rotary'] = [digest(t[0]) for t in named['position_embeddings']]
                mask = named['attention_mask']
                trace['causal_mask_shape'] = list(mask.shape) if mask is not None else None

        def on_sdpa(q, k, v, *args, **kwargs):
            if prefill_attention:
                assert not args and q.shape[0] == k.shape[0] == v.shape[0] == 4
                qheads, kheads = q.shape[1], k.shape[1]
                # Compare the same eight underlying KV heads in both native paths.
                assert qheads == 32 and kheads in (8, 32)
                key, value = k[0, ::kheads//8], v[0, ::kheads//8]
                trace['qkv'] = [digest(t) for t in (q[0], key, value)]
                trace['kv_heads'] = kheads
                trace['enable_gqa'] = kwargs.get('enable_gqa', False)
                trace['is_causal'] = kwargs.get('is_causal', False)
            output = sdpa(q, k, v, *args, **kwargs)
            if prefill_attention:
                trace['sdpa_output'] = digest(output[0])
            return output

        def on_attention_leave(module, args, output):
            nonlocal prefill_attention
            if prefill_attention:
                trace['projected_attention_output'] = digest(output[0][0])
            prefill_attention = False

        def on_forward(module, args, output):
            logits = output.logits[0,-1].detach()
            values, indices = logits.topk(2)
            trace['steps'].append(dict(logits_sha256=digest(logits), top_ids=indices.tolist(),
                                       top_logits=values.float().tolist()))

        with ExitStack() as stack:
            stack.enter_context(attention.register_forward_pre_hook(on_attention_enter, with_kwargs=True))
            stack.enter_context(attention.register_forward_hook(on_attention_leave))
            stack.enter_context(trainer.model.register_forward_hook(on_forward))
            stack.enter_context(patch.object(F, 'scaled_dot_product_attention', on_sdpa))
            result = predict(trainer, *args, **kwargs)
        generated = result[1][0, 4936:4936+len(trace['steps'])]
        trace['target_tokens'] = generated.tolist()
        assert 'sdpa_output' in trace and len(trace['steps']) == len(trace['target_tokens']) > 1
        eos = trainer.model.generation_config.eos_token_id
        eos_ids = {eos} if isinstance(eos, int) else set(eos)
        trace['first_eos_step'] = next((i for i,t in enumerate(trace['target_tokens']) if t in eos_ids), None)
        batches.append(trace)
        return result

    entry = Path(sys.argv.pop(1)).resolve()
    sys.argv[0], sys.path[0] = str(entry), str(entry.parent)
    with patch.object(CustomTrainer, 'prediction_step', trace_batch):
        runpy.run_path(str(entry), run_name='__main__')
    assert len(batches) == 2
    comparison = {}
    predictions = json.loads((folder/'decode/test/qa_results.json').read_bytes())
    assert len(predictions) == 8
    for role in ('dixtral-native-qa', 'dixtral-native-qa-independent'):
        original = folder.parent/role/'group-00000'
        receipt = json.loads((original/'completed.json').read_bytes())
        content = (original/'decode/test/qa_results.json').read_bytes()
        assert hashlib.sha256(content).hexdigest() == receipt['predictions_sha256']
        assert receipt['batch_starts'][:2] == [0, 4]
        reference = json.loads(content)[:8]
        assert len(reference) == 8
        assert all((a['prompt'], a['gt_answer']) == (b['prompt'], b['gt_answer'])
                   for a,b in zip(predictions, reference, strict=True))
        comparison[role] = dict(original_sha256=receipt['predictions_sha256'],
                                matching_answers=[a['answer']==b['answer'] for a,b in zip(predictions, reference, strict=True)])
    stages = ('layer_input', 'rotary', 'qkv', 'sdpa_output', 'projected_attention_output')
    a,b = batches
    first_logit_difference = next((i for i,(x,y) in enumerate(zip(a['steps'], b['steps']))
                                   if x['logits_sha256'] != y['logits_sha256']), None)
    def answer_tokens(batch):
        stop = batch['first_eos_step']
        return batch['target_tokens'] if stop is None else batch['target_tokens'][:stop+1]
    answers = [answer_tokens(batch) for batch in batches]
    first_token_difference = next((i for i,(x,y) in enumerate(zip(*answers)) if x != y),
                                  min(map(len,answers)) if len(answers[0]) != len(answers[1]) else None)
    result = dict(subset_sha256=hashlib.sha256((folder/'subset.json').read_bytes()).hexdigest(),
                  observation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  device=torch.cuda.get_device_name(), torch=torch.__version__, batches=batches,
                  archived_answer_checks=comparison, same_target_prefill={s:a[s]==b[s] for s in stages},
                  first_logit_difference=first_logit_difference, first_token_difference=first_token_difference)
    pending = folder/'attention-trace.pending'
    pending.write_text(json.dumps(result, indent=2)+'\n')
    pending.replace(folder/'attention-trace.json')


if __name__ == '__main__':
    main()
