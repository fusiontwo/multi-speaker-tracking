"""PLLM training (SUBSTITUTE LLM, reduced-scale retrain): 5-stage curriculum of arXiv v2 Appendix C with stage lengths scaled.

Paper: 5 stages (0-2000, 2000-3500, 3500-5000, 5000-8000, 8000-11000 steps), samples per task per stage T1/T2/T3/T4 =
2500/0/0/0, 1000/0/2500/0, 500/2500/500/0, 500/1000/500/2500, 500/2500/500/5000; batch 1 x 8 accumulation; AdamW; each stage
starts at lr 4e-5 with linear decay to 0, no warm-up; cross-entropy on the answer tokens.
Ours: the same stage mixtures (task shares of each stage), stage lengths = paper x SCALE (plan.json, fixed before training),
examples drawn per task from our pools in a fixed seeded order (cycling if a pool is exhausted).
Runs in segments: --max-minutes (<= 55) then saves ckpt/resume.pt and exits; the driver re-acquires the L lease and resumes.
Checkpoint rule (registered): the checkpoint at the end of stage 5 is THE model; validation loss is only reported.
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402
import pllm_model as M   # noqa: E402

PAPER_STAGES = [(2000, dict(T1=2500, T2=0, T3=0, T4=0)), (1500, dict(T1=1000, T2=0, T3=2500, T4=0)),
                (1500, dict(T1=500, T2=2500, T3=500, T4=0)), (3000, dict(T1=500, T2=1000, T3=500, T4=2500)),
                (3000, dict(T1=500, T2=2500, T3=500, T4=5000))]
ACCUM, LR, SEED = 8, 4e-5, 20261202
CK = C.OUT / 'ckpt'
LOG = C.OUT / 'logs'


def make_plan(scale):
    stages = []
    for steps, mix in PAPER_STAGES:
        n = int(round(steps * scale))
        tot = sum(mix.values())
        stages.append(dict(paper_steps=steps, steps=n, paper_samples=mix,
                           share={k: v / tot for k, v in mix.items()}))
    return dict(scale=scale, accum=ACCUM, lr=LR, seed=SEED, stages=stages, total_steps=sum(s['steps'] for s in stages))


def pools(store):
    P = {t: [] for t in ('T1', 'T2', 'T3', 'T4')}
    for sid, sc in store.scenes.items():
        for qi, q in enumerate(sc['qa']):
            P[q['task']].append((sid, qi))
    return P


def stage_examples(plan, P):
    """Deterministic example list per stage: per-stage task counts = round(share * steps * 8), largest remainder;
    shuffled pools consumed in order across stages (cycling with a reshuffle when exhausted); then shuffled per stage."""
    rng = random.Random(SEED)
    order = {t: rng.sample(v, len(v)) for t, v in P.items()}
    cursor = {t: 0 for t in P}
    out = []
    for st in plan['stages']:
        n = st['steps'] * ACCUM
        raw = {t: st['share'][t] * n for t in P}
        cnt = {t: int(math.floor(raw[t])) for t in P}
        for t in sorted(P, key=lambda t: raw[t] - cnt[t], reverse=True)[: n - sum(cnt.values())]:
            cnt[t] += 1
        ex = []
        for t in ('T1', 'T2', 'T3', 'T4'):
            for _ in range(cnt[t]):
                if cursor[t] >= len(order[t]):
                    order[t] = rng.sample(P[t], len(P[t]))
                    cursor[t] = 0
                ex.append(order[t][cursor[t]])
                cursor[t] += 1
        rng.shuffle(ex)
        out.append(dict(counts=cnt, examples=ex))
    return out


def example_tensors(model, tok, fe, store, sid, qi, device, mono='dry'):
    sc = store.scenes[sid]
    q = sc['qa'][qi]
    x = store.dry_mono(sid) if mono == 'dry' else store.eval_mono(sid)
    aud = M.audio_embeds(model, fe, x, device)
    ids = M.prompt_ids(tok, C.PROMPTS[q['task']]['system'], q['user'], len(aud), spatial=True)
    ans = M.answer_ids(tok, q['answer'])
    return ids, ans, aud, store.spatial(sid)


def loss_of(model, proj, ids, ans, aud, spatial):
    x = M.build_embeds(model, proj, ids + ans, aud, spatial)
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model.language_model(inputs_embeds=x[None], use_cache=False, logits_to_keep=len(ans) + 1)
    logits = out.logits[0, :-1].float()                                     # predicts ans tokens
    tgt = torch.tensor(ans, device=logits.device)
    return torch.nn.functional.cross_entropy(logits, tgt)


@torch.no_grad()
def val_loss(model, tok, fe, proj, vstore, device):
    model.eval()
    proj.eval()
    per = {}
    for sid, sc in vstore.scenes.items():
        for qi, q in enumerate(sc['qa']):
            ids, ans, aud, sp = example_tensors(model, tok, fe, vstore, sid, qi, device)
            per.setdefault(q['task'], []).append(float(loss_of(model, proj, ids, ans, aud, sp)))
    res = {t: float(np.mean(v)) for t, v in sorted(per.items())}
    res['all'] = float(np.mean([x for v in per.values() for x in v]))
    return res


def save(state, path):
    """Disk rule (7 GB stream cap): Adam moments stored in bf16 (cast back to fp32 on load), file overwritten in place."""
    opt = dict(state['opt'])
    opt['state'] = {i: {k: (v.to(torch.bfloat16) if torch.is_tensor(v) and v.dim() > 0 else v) for k, v in st.items()}
                    for i, st in opt['state'].items()}
    state = dict(state, opt=opt)
    torch.save(state, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--max-minutes', type=float, default=55.0)
    ap.add_argument('--smoke-steps', type=int, default=0, help='run N optimizer steps on stage-1 data, no save (timing)')
    a = ap.parse_args()
    t_start = time.time()
    device = 'cuda'
    total_mem = M.cap_memory(11.0)
    torch.manual_seed(SEED)
    CK.mkdir(exist_ok=True)
    plan = json.loads((C.OUT / 'plan.json').read_text())
    model, tok, fe, proj, info = M.load(device, lora=True)
    lm = model.language_model
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    lm.config.use_cache = False
    params = [p for n, p in lm.named_parameters() if p.requires_grad] + list(proj.parameters())
    n_lora = sum(p.numel() for n, p in lm.named_parameters() if p.requires_grad)
    n_proj = sum(p.numel() for p in proj.parameters())
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    store = M.Store('val' if a.smoke_steps else 'train')
    vstore = M.Store('val')
    stages = stage_examples(plan, pools(store))
    state = dict(stage=0, step_in_stage=0, global_step=0, val=[], done=False)
    resume = CK / 'resume.pt'
    if resume.exists() and not a.smoke_steps:
        ck = torch.load(resume, map_location='cpu', weights_only=False)
        M.load_lora_state(model, ck['lora'])
        proj.load_state_dict(ck['proj'])
        opt.load_state_dict(ck['opt'])
        state = ck['state']
        torch.set_rng_state(ck['rng_cpu'])
        torch.cuda.set_rng_state(ck['rng_cuda'])
        print(f'resumed {state}', flush=True)
    if state['done']:
        print('training already complete', flush=True)
        return
    logf = open(LOG / ('smoke.jsonl' if a.smoke_steps else 'train.jsonl'), 'a')
    meta = dict(event='segment_start', time=time.strftime('%Y-%m-%d %H:%M:%S'), lora_params=n_lora, proj_params=n_proj,
                speech_adapter=info, device_total_gib=total_mem / 2 ** 30, state=state)
    logf.write(json.dumps(meta) + '\n')
    logf.flush()
    print(json.dumps(meta), flush=True)
    if state['global_step'] == 0 and not state['val'] and not a.smoke_steps:
        v = val_loss(model, tok, fe, proj, vstore, device)
        state['val'].append(dict(after_stage=0, global_step=0, **v))
        logf.write(json.dumps(dict(event='val', global_step=0, **v)) + '\n')
        logf.flush()
    torch.cuda.reset_peak_memory_stats()
    while state['stage'] < len(plan['stages']):
        si = state['stage']
        st = plan['stages'][si]
        exs = stages[si]['examples']
        while state['step_in_stage'] < st['steps']:
            if (time.time() - t_start) / 60 > a.max_minutes and not a.smoke_steps:
                save(dict(lora=M.lora_state(model), proj=proj.state_dict(), opt=opt.state_dict(), state=state,
                          rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(), plan=plan), resume)
                logf.write(json.dumps(dict(event='segment_end', time=time.strftime('%H:%M:%S'), state=state)) + '\n')
                print('segment end, checkpoint saved', flush=True)
                return
            k = state['step_in_stage']
            lr = LR * (1 - k / st['steps'])                                 # linear decay to 0, no warm-up, per stage
            for g in opt.param_groups:
                g['lr'] = lr
            model.language_model.train()                                    # frozen audio encoder/Q-former stay in eval mode
            proj.train()
            t0 = time.time()
            losses, toks = [], 0
            for j in range(ACCUM):
                sid, qi = exs[k * ACCUM + j]
                ids, ans, aud, sp = example_tensors(model, tok, fe, store, sid, qi, device)
                loss = loss_of(model, proj, ids, ans, aud, sp)
                (loss / ACCUM).backward()
                losses.append(float(loss))
                toks += len(ids) + len(ans)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            state['step_in_stage'] += 1
            state['global_step'] += 1
            rec = dict(event='step', stage=si + 1, step=state['global_step'], lr=lr, loss=float(np.mean(losses)),
                       grad_norm=float(gn), tokens=toks, sec=time.time() - t0,
                       peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)
            logf.write(json.dumps(rec) + '\n')
            if state['global_step'] % 10 == 0 or a.smoke_steps:
                logf.flush()
                print(json.dumps(rec), flush=True)
            if a.smoke_steps and state['global_step'] >= a.smoke_steps:
                return
        v = val_loss(model, tok, fe, proj, vstore, device)
        state['val'].append(dict(after_stage=si + 1, global_step=state['global_step'], **v))
        logf.write(json.dumps(dict(event='val', stage=si + 1, global_step=state['global_step'], **v)) + '\n')
        logf.flush()
        print('val', si + 1, v, flush=True)
        state['stage'] += 1
        state['step_in_stage'] = 0
        state['done'] = state['stage'] >= len(plan['stages'])
        save(dict(lora=M.lora_state(model), proj=proj.state_dict(), opt=opt.state_dict(), state=state,
                  rng_cpu=torch.get_rng_state(), rng_cuda=torch.cuda.get_rng_state(), plan=plan), resume)
    logf.write(json.dumps(dict(event='training_complete', time=time.strftime('%Y-%m-%d %H:%M:%S'), state=state)) + '\n')
    print('training complete', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'plan':
        p = make_plan(float(sys.argv[2]))
        (C.OUT / 'plan.json').write_text(json.dumps(p, indent=1))
        print(json.dumps(p))
    else:
        main()
