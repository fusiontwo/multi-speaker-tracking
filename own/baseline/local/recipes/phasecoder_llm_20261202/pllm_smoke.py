"""PLLM pre-training checks (SUBSTITUTE LLM): tensor shapes end to end, speech-adapter merge vs the PEFT route, baseline ASR."""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402
import pllm_model as M   # noqa: E402

dev = 'cuda'
M.cap_memory(11.0)
rep = {}
vs = M.Store('val')
sid = next(s for s, sc in vs.scenes.items() if sc['qa'][0]['task'] == 'T3' and all(not x['dropped'] for x in sc['sources']))
sc = vs.scenes[sid]
mono = vs.dry_mono(sid)
asr_prompt = 'can you transcribe the speech into a written format?'
model, tok, fe, proj, info = M.load(dev, lora=True)
rep['speech_adapter_merge'] = info
aud = M.audio_embeds(model, fe, mono, dev)
sp = vs.spatial(sid)
ids = M.prompt_ids(tok, C.PROMPTS['T3']['system'], sc['qa'][0]['user'], len(aud), spatial=True)
ans = M.answer_ids(tok, sc['qa'][0]['answer'])
x = M.build_embeds(model, proj, ids + ans, aud, sp)
with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
    s_tok = proj(sp.to(dev))
rep['shapes'] = dict(scene=sid, scene_seconds=sc['n_samples'] / 16000, mono=list(mono.shape), audio_tokens=list(aud.shape),
                     spatial_in=list(sp.shape), spatial_tokens=list(s_tok.shape), prompt_ids=len(ids), answer_ids=len(ans),
                     inputs_embeds=list(x.shape), bsa_pos=ids.index(M.BSA), esa_pos=ids.index(M.ESA),
                     first_audio_pos=ids.index(M.AUDIO), n_spatial_ph=ids.count(M.SPATIAL_PH))
lm = model.language_model
rep['lora'] = dict(modules=sum(1 for n, m in lm.named_modules() if n.endswith('lora_A')),
                   params=sum(p.numel() for n, p in lm.named_parameters() if p.requires_grad),
                   trainable_outside_lora=[n for n, p in model.named_parameters() if p.requires_grad and 'lora_' not in n][:3],
                   proj_params=sum(p.numel() for p in proj.parameters()))
# one forward + backward
lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
lm.train()
lm.config.use_cache = False
torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
import pllm_train as T
loss = T.loss_of(model, proj, ids, ans, aud, sp)
loss.backward()
torch.cuda.synchronize()
g_proj = float(sum(p.grad.norm() ** 2 for p in proj.parameters()) ** 0.5)
g_lora = float(sum(p.grad.norm() ** 2 for n, p in lm.named_parameters() if p.requires_grad and p.grad is not None) ** 0.5)
rep['fwd_bwd'] = dict(loss=float(loss), sec=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30,
                      grad_norm_projector=g_proj, grad_norm_lora=g_lora)
print(json.dumps(rep), flush=True)
del model, proj, lm, x, loss
torch.cuda.empty_cache()

# baseline (released model, merged speech adapter, no LoRA) vs the PEFT route (transformers load_adapter, unmerged)
def asr_inputs(tok, n_audio):
    msgs = [{'role': 'user', 'content': '<|audio|>' + asr_prompt}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False)['input_ids']
    p = ids.index(M.AUDIO)
    return ids[:p] + [M.AUDIO] * n_audio + ids[p + 1:], text
one = sc['sources'][0]
mono1 = M.read_flac(one['utt'], one['n'])
outs = {}
for route in ('merged', 'peft'):
    from transformers import GraniteSpeechForConditionalGeneration
    if route == 'merged':
        model, tok, fe, _, _ = M.load(dev, lora=False)
    else:
        model = GraniteSpeechForConditionalGeneration.from_pretrained(str(M.VIEW_DIR), torch_dtype=torch.bfloat16)
        model.load_adapter(str(M.MODEL_DIR))
        model.enable_adapters()
        model.to(dev).eval()
    feats = fe([torch.from_numpy(mono1)], device=dev)
    ids, text = asr_inputs(tok, int(feats['audio_embed_sizes'][0]))
    with torch.no_grad():
        o = model(input_ids=torch.tensor([ids], device=dev), input_features=feats['input_features'].to(dev, torch.bfloat16),
                  input_features_mask=feats['input_features_mask'].to(dev))
        gen = model.generate(input_ids=torch.tensor([ids], device=dev), input_features=feats['input_features'].to(dev, torch.bfloat16),
                             input_features_mask=feats['input_features_mask'].to(dev), max_new_tokens=200, do_sample=False)
    outs[route] = dict(logits=o.logits[0, -1].float().cpu(), text=tok.decode(gen[0, len(ids):], skip_special_tokens=True))
    del model
    torch.cuda.empty_cache()
d = (outs['merged']['logits'] - outs['peft']['logits']).abs()
rep['merge_check'] = dict(utt=one['utt'], reference=one['text'], merged=outs['merged']['text'], peft=outs['peft']['text'],
                          same_text=outs['merged']['text'] == outs['peft']['text'], last_logit_max_abs_diff=float(d.max()),
                          last_logit_argmax_equal=bool(outs['merged']['logits'].argmax() == outs['peft']['logits'].argmax()))
print(json.dumps(rep['merge_check']), flush=True)
(C.OUT / 'checks').mkdir(exist_ok=True)
(C.OUT / 'checks/smoke.json').write_text(json.dumps(rep, indent=1))
