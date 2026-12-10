"""PLLM spatial-information controls (registered 2026-12-02 18:58; SUBSTITUTE LLM reference experiment, Granite SFT checkpoint).

Conditions (only the spatial tokens change; prompt and mono input identical - their sha256 is written per example):
  sft       unmodified                       zero     188 projected spatial soft tokens set to 0 (BSA/ESA kept)
  shuffle   PhaseCoder embeddings of the next scene of the same task subset (cyclic shift by one, specs order)
  rotate90  embeddings recomputed with microphone coordinates rotated +90 deg (controls/emb-<split>-rot90.npy)
Usage (GPU, both leases): pllm_controls.py --split test|rsl --conds sft,zero,shuffle[,rotate90]
Output: controls/<cond>-<split>sub.jsonl (rotate90 rows carry the rotated-truth reference).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402
import pllm_model as M   # noqa: E402
from pllm_eval import generate  # noqa: E402

CD = C.OUT / 'controls'


def load_specs(path):
    return [json.loads(l) for l in path.read_text().splitlines()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', required=True)
    ap.add_argument('--conds', required=True)
    ap.add_argument('--batch', type=int, default=16)
    a = ap.parse_args()
    device = 'cuda'
    M.cap_memory(11.0)
    model, tok, fe, proj, info = M.load(device, lora=True)
    ck = torch.load(C.OUT / 'ckpt/resume.pt', map_location='cpu', weights_only=False)
    assert ck['state']['done']
    M.load_lora_state(model, ck['lora'])
    proj.load_state_dict(ck['proj'])
    proj.eval()
    model.eval()
    model.language_model.config.use_cache = True
    store = M.Store(a.split)
    tag = f'{a.split}sub'
    sub = load_specs(C.OUT / f'data/specs-{tag}.jsonl')
    rot = {sc['id']: sc for sc in load_specs(C.OUT / f'data/specs-{tag}-rot90.jsonl')}
    rot_E = rot_index = None
    if (CD / f'emb-{a.split}-rot90.npy').exists():
        rot_E = np.load(CD / f'emb-{a.split}-rot90.npy', mmap_mode='r')
        rot_index = json.loads((CD / f'index-{a.split}-rot90.json').read_text())
    # cyclic shift by one inside each task subset (specs order) for the shuffle control
    by_task = {}
    for sc in sub:
        for qi, q in enumerate(sc['qa']):
            by_task.setdefault(q['task'], []).append((sc['id'], qi, q))
    donor = {}
    for t, lst in by_task.items():
        for k, (sid, qi, q) in enumerate(lst):
            donor[(sid, qi)] = lst[(k + 1) % len(lst)][0]

    def spatial_for(cond, sid, qi):
        if cond in ('sft', 'zero'):
            return store.spatial(sid)
        if cond == 'shuffle':
            return store.spatial(donor[(sid, qi)])
        if cond == 'rotate90':
            r = rot_index[sid]
            e = np.asarray(rot_E[r['offset']: r['offset'] + r['K'] + 1], dtype=np.float32)
            out = np.repeat(e[-1:], C.N_SPATIAL, axis=0)
            out[:r['K']] = e[:-1]
            return torch.from_numpy(out)
        raise KeyError(cond)

    CD.mkdir(exist_ok=True)
    for cond in a.conds.split(','):
        t_cond = time.time()
        rows = []
        for task, lst in by_task.items():
            if cond == 'rotate90' and task == 'T4':
                continue
            lst = sorted(lst, key=lambda x: (store.scenes[x[0]]['n_samples'], len(x[2]['user'])))
            for b in range(0, len(lst), a.batch):
                chunk = []
                for sid, qi, q in lst[b:b + a.batch]:
                    mono = store.eval_mono(sid)
                    with torch.no_grad():
                        aud = M.audio_embeds(model, fe, mono, device)
                        ids = M.prompt_ids(tok, C.PROMPTS[q['task']]['system'], q['user'], len(aud), spatial=True)
                        x = M.build_embeds(model, proj, ids, aud, spatial_for(cond, sid, qi))
                        if cond == 'zero':
                            sp = torch.tensor(ids, device=device) == M.SPATIAL_PH
                            x = x.masked_fill(sp[:, None], 0.0)
                    ref = q['answer']
                    if cond == 'rotate90':
                        ref = [rq for rq in rot[sid]['qa'] if rq['task'] == q['task'] and rq['user'] == q['user']][0]['answer']
                    chunk.append((sid, qi, q, x, ref, hashlib.sha256(mono.tobytes()).hexdigest()[:16],
                                  hashlib.sha256(np.asarray([i for i in ids if i != M.SPATIAL_PH]).tobytes()).hexdigest()[:16]))
                out = generate(model, [c[3] for c in chunk], device)
                for c, o in zip(chunk, out):
                    toks = o.tolist()
                    if M.EOS in toks:
                        toks = toks[:toks.index(M.EOS)]
                    rows.append(dict(id=c[0], qa=c[1], task=c[2]['task'], category=c[2].get('category'), user=c[2]['user'],
                                     reference=c[4], prediction=tok.decode(toks, skip_special_tokens=True),
                                     new_tokens=len(toks), mono_sha=c[5], prompt_sha=c[6], condition=cond))
                del chunk, out
        with open(CD / f'{cond}-{tag}.jsonl', 'w') as f:
            for r in rows:
                f.write(json.dumps(r) + '\n')
        print(json.dumps(dict(cond=cond, split=a.split, examples=len(rows), sec=time.time() - t_cond,
                              peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30)), flush=True)


if __name__ == '__main__':
    main()
