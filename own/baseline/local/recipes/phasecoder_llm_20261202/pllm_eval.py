"""PLLM evaluation generation (SUBSTITUTE LLM). Greedy decoding, at most 1024 new tokens (Sec. 4.2).

Conditions (never mixed):
  baseline  released granite-speech-3.3-2b (its speech LoRA merged), Appendix D system + user prompt, mono audio, NO spatial
            tokens (the paper's "Gemma (Baseline)" row: the model prior to SFT)
  sft       + trained projector + LoRA (ckpt/resume.pt at the end of stage 5, the registered checkpoint), spatial tokens
Splits: test (synthetic, held-out test-clean speakers; mono = mean of the 8 channels + 10 dB), rsl (RSL2019 QA, if built).
Output: eval/<condition>-<split>.jsonl (one line per example) and eval/<condition>-<split>-run.json (timing, VRAM).
Run (L lease): flock .artifacts/large-gpu.lock taskset -c 8-11 nice -n 10 env/dixtral-gpu/bin/python -I -B pllm_eval.py \
  --condition sft --split test
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402
import pllm_model as M   # noqa: E402

MAX_NEW = 1024


def items(store):
    out = []
    for sid, sc in store.scenes.items():
        for qi, q in enumerate(sc['qa']):
            out.append((sid, qi, q))
    return out


@torch.no_grad()
def prepare(model, tok, fe, proj, store, sid, q, spatial, device):
    mono = store.eval_mono(sid)
    aud = M.audio_embeds(model, fe, mono, device)
    ids = M.prompt_ids(tok, C.PROMPTS[q['task']]['system'], q['user'], len(aud), spatial=spatial)
    x = M.build_embeds(model, proj, ids, aud, store.spatial(sid) if spatial else None)
    return x, len(mono) / C.FS


@torch.no_grad()
def generate(model, embs, device):
    L = max(len(e) for e in embs)
    pad = model.language_model.get_input_embeddings()(torch.tensor([M.EOS], device=device))[0]
    X = torch.stack([torch.cat([pad[None].expand(L - len(e), -1), e]) for e in embs])
    A = torch.stack([torch.cat([torch.zeros(L - len(e), dtype=torch.long, device=device),
                                torch.ones(len(e), dtype=torch.long, device=device)]) for e in embs])
    out = model.language_model.generate(inputs_embeds=X, attention_mask=A, max_new_tokens=MAX_NEW, do_sample=False,
                                        eos_token_id=M.EOS, pad_token_id=M.EOS, use_cache=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', choices=['baseline', 'sft'], required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--single-stream', type=int, default=32, help='examples timed alone (batch 1) for the RTF')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--device', default='cuda', help='cpu = code-path dry run only (outputs not used)')
    ap.add_argument('--out-tag', default='')
    a = ap.parse_args()
    device = a.device
    cuda = device == 'cuda'
    if cuda:
        M.cap_memory(11.0)
    spatial = a.condition == 'sft'
    model, tok, fe, proj, info = M.load(device, lora=spatial)
    ck_info = None
    if spatial:
        ck = torch.load(C.OUT / 'ckpt/resume.pt', map_location='cpu', weights_only=False)
        assert ck['state']['done'], 'registered checkpoint = end of stage 5; training not complete'
        M.load_lora_state(model, ck['lora'])
        proj.load_state_dict(ck['proj'])
        proj.eval()
        ck_info = dict(state=ck['state'])
    model.eval()
    model.language_model.config.use_cache = True
    store = M.Store(a.split)
    its = items(store)
    if a.limit:
        its = its[:a.limit]
    od = C.OUT / 'eval'
    od.mkdir(exist_ok=True)
    tag = f'{a.condition}-{a.split}' + (f'-limit{a.limit}' if a.limit else '') + a.out_tag
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    # single-stream timing (batch 1) on the first examples of each task
    ss = []
    per_task = max(1, a.single_stream // 4)
    for task in ('T1', 'T2', 'T3', 'T4'):
        for sid, qi, q in [x for x in its if x[2]['task'] == task][:per_task]:
            if cuda:
                torch.cuda.synchronize()
            t0 = time.time()
            x, dur = prepare(model, tok, fe, proj, store, sid, q, spatial, device)
            out = generate(model, [x], device)
            if cuda:
                torch.cuda.synchronize()
            ss.append(dict(task=task, sec=time.time() - t0, audio_sec=dur, new_tokens=int((out[0] != M.EOS).sum())))
    # batched pass over all examples: grouped by task, sorted by prompt length
    res = []
    t_all = time.time()
    audio_total = 0.0
    for task in ('T1', 'T2', 'T3', 'T4'):
        grp = sorted([x for x in its if x[2]['task'] == task],
                     key=lambda x: (store.scenes[x[0]]['n_samples'], len(x[2]['user'])))
        for b in range(0, len(grp), a.batch):
            chunk = []
            for sid, qi, q in grp[b:b + a.batch]:
                x, dur = prepare(model, tok, fe, proj, store, sid, q, spatial, device)
                chunk.append((len(x), sid, qi, q, x, dur))
                audio_total += dur
            out = generate(model, [r[4] for r in chunk], device)
            for r, o in zip(chunk, out):
                toks = o.tolist()
                if M.EOS in toks:
                    toks = toks[:toks.index(M.EOS)]
                res.append(dict(id=r[1], qa=r[2], task=r[3]['task'], category=r[3].get('category'), user=r[3]['user'],
                                reference=r[3]['answer'], prediction=tok.decode(toks, skip_special_tokens=True),
                                new_tokens=len(toks), hit_max=len(toks) >= MAX_NEW))
            del chunk, out
            print(f'{time.strftime("%H:%M:%S")} {task} {min(b + a.batch, len(grp))}/{len(grp)}', flush=True)
    wall = time.time() - t_all
    with open(od / f'{tag}.jsonl', 'w') as f:
        for r in res:
            f.write(json.dumps(r) + '\n')
    run = dict(condition=a.condition, split=a.split, label='SUBSTITUTE LLM (granite-speech-3.3-2b), not PhaseCoder Gemma',
               examples=len(res), batch=a.batch, max_new_tokens=MAX_NEW, decoding='greedy', checkpoint=ck_info,
               speech_adapter=info, batched_wall_sec=wall, audio_sec=audio_total, rtf_batched=wall / audio_total,
               single_stream=dict(n=len(ss), rtf=sum(s['sec'] for s in ss) / sum(s['audio_sec'] for s in ss),
                                  mean_sec=float(np.mean([s['sec'] for s in ss])), rows=ss),
               peak_vram_gib=torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else None,
               peak_vram_reserved_gib=torch.cuda.max_memory_reserved() / 2 ** 30 if cuda else None,
               note='RTF covers the LLM stage (mono feature extraction, LLM audio encoder, projector, generation); the PhaseCoder '
                    'spatial tokens are precomputed (render step) and timed separately.')
    (od / f'{tag}-run.json').write_text(json.dumps(run, indent=1))
    print(json.dumps({k: v for k, v in run.items() if k != 'single_stream'}), flush=True)


if __name__ == '__main__':
    main()
