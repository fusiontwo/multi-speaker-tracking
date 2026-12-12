"""Inspect native prefill masks for the same summary in its two original NSF-QA batches."""
import argparse
import math
from pathlib import Path
import sys
from unittest.mock import patch

from lhotse import CutSet
from safetensors import safe_open
import torch
from transformers import AutoProcessor, LlamaConfig
from transformers import masking_utils
from transformers.integrations import sdpa_attention
from transformers.models.llama.modeling_llama import LlamaAttention, LlamaRMSNorm, LlamaRotaryEmbedding
import yaml

from dixtral_qa_native import read, write
from dixtral_qa_native_batch import base, root, roster, sha, source
from verify_dixtral_qa_acoustic_inputs import DataCollatorQA, TS_QA_Dataset, get_text_norm, tensor_receipt


def mask_contract(mask, config):
    batch, length = mask.shape
    # The upstream function reads only the shape, device and dtype of these embeddings.
    shape_input = torch.empty((batch, length, 1), dtype=torch.bfloat16)
    positions = mask.long().cumsum(-1) - 1
    positions.masked_fill_(mask == 0, 1)
    causal = masking_utils.create_causal_mask(
        config=config, input_embeds=shape_input, attention_mask=mask,
        cache_position=torch.arange(length), past_key_values=None, position_ids=positions)
    expected = torch.ones(length, length, dtype=torch.bool).tril_()
    if causal is not None:
        assert causal.dtype == torch.bool and torch.equal(causal[0, 0], expected)
    return dict(row_lengths=mask.sum(dim=-1).tolist(), target_positions=tensor_receipt(positions[0]),
                explicit_mask=causal is not None, explicit_shape=None if causal is None else list(causal.shape),
                target_allowed_pairs=int(expected.sum()), target_causal_relation_sha256=tensor_receipt(expected)['sha256'])


@torch.inference_mode()
def compare_text_suffix(model, config, target_ids):
    """Isolate native attention dispatch on CPU using a real token suffix and released layer-0 weights."""
    audio_id = read(model/'config.json')['audio_token_id']
    offset = int((target_ids == audio_id).nonzero()[-1, 0]) + 1
    ids = target_ids[offset:]
    assert 1 < len(ids) < 256
    prefix = 'language_model.model.'
    weight_map = read(model/'model.safetensors.index.json')['weight_map']
    with torch.device('meta'):
        attention = LlamaAttention(config, layer_idx=0)
        norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    names = {k: prefix+'layers.0.self_attn.'+k for k in attention.state_dict()}
    embed = prefix+'embed_tokens.weight'
    norm_key = prefix+'layers.0.input_layernorm.weight'
    shard, = {weight_map[k] for k in (embed, norm_key, *names.values())}
    with safe_open(model/shard, framework='pt') as store:
        checkpoint_dtype = store.get_tensor(norm_key).dtype
        attention.load_state_dict({k: store.get_tensor(v).to(torch.bfloat16) for k,v in names.items()}, assign=True)
        norm.load_state_dict({'weight': store.get_tensor(norm_key).to(torch.bfloat16)}, assign=True)
        embeddings = store.get_tensor(embed)[ids].to(torch.bfloat16)
    hidden = norm(embeddings).unsqueeze(0).repeat(4, 1, 1)
    positions = torch.arange(offset, offset+len(ids))[None, :].expand(4, -1)
    rotary = LlamaRotaryEmbedding(config)(hidden, positions)
    causal = torch.ones((4, 1, len(ids), len(ids)), dtype=torch.bool).tril()
    causal[1:, :, :, 0] = False
    attention.eval()
    native = torch.nn.functional.scaled_dot_product_attention
    calls, outputs = [], []

    def observe(q, k, v, **kwargs):
        stride = k.shape[1] // config.num_key_value_heads
        target_qkv = [tensor_receipt(t.contiguous().view(torch.uint8)) for t in (q[0], k[0, ::stride], v[0, ::stride])]
        result = native(q, k, v, **kwargs)
        calls.append(dict(kv_heads=k.shape[1], enable_gqa=kwargs.get('enable_gqa', False),
                          is_causal=kwargs['is_causal'], target_qkv=target_qkv))
        outputs.append(result[0].clone())
        return result

    with patch.object(torch.nn.functional, 'scaled_dot_product_attention', observe):
        projected = [attention(hidden, position_embeddings=rotary, attention_mask=mask)[0][0] for mask in (None, causal)]
    assert [call['kv_heads'] for call in calls] == [config.num_key_value_heads, config.num_attention_heads]
    assert calls[0]['target_qkv'] == calls[1]['target_qkv']
    def difference(a, b):
        delta = (a.float()-b.float()).abs()
        return dict(elements=a.numel(), different=int(torch.count_nonzero(delta)), max_absolute=float(delta.max()))
    return dict(scope='Single CPU BF16 layer, original question text suffix only, duplicated across four rows. Both calls use identical inputs. CUDA full-sequence effects require independent evidence.',
                offset=offset, tokens=tensor_receipt(ids), weight_file=shard, checkpoint_dtype=str(checkpoint_dtype),
                sdpa_implementation_sha256=sha(Path(sdpa_attention.__file__)), calls=calls,
                target_attention=difference(*outputs), target_projection=difference(*projected))


def main():
    inputs = base/'evidence/inputs'
    previous = inputs/'dixtral-native-summary-repetitions.json'
    pilot = read(previous)['pilot']
    model = root/'models/dixtral'
    cfg = yaml.safe_load((root/'outputs/dixtral-native-qa/group-00000/hydra/.hydra/config.yaml').read_bytes())
    config = LlamaConfig(**read(model/'config.json')['text_config'])
    config._attn_implementation = 'sdpa'
    processor = AutoProcessor.from_pretrained(model, trust_remote_code=True, local_files_only=True)
    dataset = TS_QA_Dataset([CutSet.from_file(source).to_eager()], feature_extractor=processor.feature_extractor,
                            audio_cache_size=1, text_norm=get_text_norm(cfg['data']['eval_text_norm']),
                            global_lang_id=cfg['data']['global_lang_id'])
    collate = DataCollatorQA(processor=processor, max_length=cfg['training']['generation_max_length'],
                            prep_for_generate=True, num_soft_prompts=cfg['model']['num_soft_prompts'],
                            model_id=cfg['model']['dixtral_base_model'])
    masks, contracts = {}, {}
    for start in (0, 4):
        row = pilot['rows'][str(start)]
        assert row['native_row'] == 0 and row['batch_start'] == start
        batch = collate([dataset[i] for i in range(start, start+4)])
        assert all(tensor_receipt(batch[key]) == value for key,value in pilot['batch_inputs'][str(start)].items())
        assert tensor_receipt(batch['input_ids'][0])['sha256'] == row['padded_ids_sha256']
        masks[start] = batch['attention_mask']
        if start == 0:
            target_ids = batch['input_ids'][0].clone()
        else:
            assert torch.equal(target_ids, batch['input_ids'][0])
        contracts[str(start)] = mask_contract(masks[start], config)
        del batch
    assert torch.equal(masks[0][0], masks[4][0])
    assert contracts['0']['target_positions'] == contracts['4']['target_positions']
    assert contracts['0']['explicit_mask'] is False and contracts['4']['explicit_mask'] is True
    assert contracts['0']['target_causal_relation_sha256'] == contracts['4']['target_causal_relation_sha256']
    # Hold the repeated target fixed and change only its three companions' padding bits.
    crossed = masks[0].clone()
    crossed[1:] = masks[4][1:]
    assert mask_contract(crossed, config) == contracts['4']
    result = dict(scope='Native collator and pinned Transformers SDPA mask builder on CPU. The numerical effect of CUDA attention kernels requires a raw device trace.',
                  python=sys.executable, torch=torch.__version__, pilot_sha256=sha(previous),
                  mask_builder_sha256=sha(Path(masking_utils.__file__)), cutset_sha256=sha(source),
                  raw_audio_sha256=pilot['raw_recording_sha256'], cut=pilot['cut'], speaker=pilot['speaker'],
                  original_batches=contracts, companion_mask_crossover_verified=True)
    write(inputs/'dixtral-native-summary-attention-masks.json', result)
    suffix = compare_text_suffix(model, config, target_ids)
    suffix['mask_audit_sha256'] = sha(inputs/'dixtral-native-summary-attention-masks.json')
    suffix['checkpoint_revision'] = read(base/'locks/hub.json')['dixtral']['revision']
    write(inputs/'dixtral-native-summary-text-suffix.json', suffix)
    print(suffix['target_attention'], suffix['target_projection'])
    print([(k,v['row_lengths'],v['explicit_shape']) for k,v in contracts.items()])


def completed_gpu():
    from dixtral_rouge import f1
    from rouge_score.rouge_scorer import RougeScorer

    folder=root/'outputs/dixtral-native-summary-attention-control'
    evidence=base/'evidence/inputs'
    trace_file=folder/'attention-trace.json'
    trace=read(trace_file)
    subset=read(folder/'subset.json')
    runtime=read(folder/'runtime.json')
    assert trace['subset_sha256']==sha(folder/'subset.json')
    assert trace['observation_sha256']==runtime['attention_observer_sha256']==sha(base/'recipes/dixtral_trace_summary_attention.py')
    proof,_,sequence=roster()
    assert (subset['start'],subset['end'],subset['batch_size'])==(0,8,4)
    assert subset['full_cutset_sha256']==proof['cutset_sha256'] and subset['selected_cutset_sha256']==runtime['inputs']==sha(folder/'reference.jsonl.gz')
    answers=read(folder/'decode/test/qa_results.json')
    assert len(answers)==8 and answers[0]['prompt']==answers[4]['prompt']
    for k in ('dixtral-native-qa','dixtral-native-qa-independent'):
        original=root/'outputs'/k/'group-00000'
        released=original/'decode/test/qa_results.json'
        assert read(original/'completed.json')['predictions_sha256']==sha(released)==trace['archived_answer_checks'][k]['original_sha256']
        assert read(released)[:8]==answers and all(trace['archived_answer_checks'][k]['matching_answers'])
    uid,speaker,_=sequence[0]
    audio=subset['raw_recordings'][uid]
    assert sha(Path(audio['path']))==audio['sha256']
    refs=[]
    for i,(cut,who,qa) in enumerate(sequence[:5]):
        assert (cut,who,qa['qa_type'])==(uid,speaker,'summary') and qa['gt_answer'].strip()==answers[i]['gt_answer'].strip()
        refs.append(qa['gt_answer'])
    official=RougeScorer(['rougeL'],use_stemmer=False)
    scores=[]
    for index in (0,4):
        answer=answers[index]['answer']
        manual=[f1(answer,r) for r in refs]
        lib=[official.score(r,answer)['rougeL'].fmeasure for r in refs]
        assert all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(manual,lib,strict=True))
        scores.append(100*max(lib))
    measured=next(r for r in read(evidence/'dixtral-summary-repeat-score-sensitivity.json')['prompts'] if r['cut']==uid and r['speaker']==speaker)
    assert all(math.isclose(score,measured['best_of_five_by_occurrence'][idx],abs_tol=1e-10) for score,idx in zip(scores,(0,4)))
    a,b=trace['batches']
    first=trace['first_token_difference']
    assert first is not None and a['target_tokens'][:first]==b['target_tokens'][:first] and a['target_tokens'][first]!=b['target_tokens'][first]
    assert trace['first_logit_difference']==0 and a['steps'][0]['logits_sha256']!=b['steps'][0]['logits_sha256']
    assert trace['same_target_prefill']==dict(layer_input=True,rotary=True,qkv=True,sdpa_output=False,projected_attention_output=False)
    report=dict(trace_sha256=sha(trace_file),source_observer_sha256=trace['observation_sha256'],environment=runtime,
                full_cutset_sha256=proof['cutset_sha256'],recording=uid,speaker=speaker,audio_sha256=audio['sha256'],
                source_answers_sha256=sha(folder/'decode/test/qa_results.json'),independent_checks=trace['archived_answer_checks'],
                same_target=trace['same_target_prefill'],mask_shapes=[r['causal_mask_shape'] for r in (a,b)],
                key_value_heads=[r['kv_heads'] for r in (a,b)],first_logit_difference=0,
                matching_greedy_prefix=first,emitted_tokens=[r['target_tokens'][first] for r in (a,b)],
                logits_at_first_token_difference=[r['steps'][first] for r in (a,b)],
                scores_with_same_five_references=scores,difference=scores[1]-scores[0],
                scope='Two original four-question batches. The first observed divergence at layer 0 is the SDPA output. This control does not determine the publication-wide ROUGE-L.')
    write(evidence/'dixtral-native-summary-attention-gpu.json',report)
    print(uid,speaker,first,report['emitted_tokens'],scores,report['difference'])


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--completed-gpu',action='store_true')
    if parser.parse_args().completed_gpu:
        completed_gpu()
    else:
        main()
