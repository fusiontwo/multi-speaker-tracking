"""PLLM model: SUBSTITUTE LLM (ibm-granite/granite-speech-3.3-2b @ 4ac2f02f, Apache-2.0), not PhaseCoder's Gemma system.

Structure kept from arXiv v2 Sec. 3.3: frozen PhaseCoder-6M spatial embeddings (256-D, 160 ms hop, 188 tokens per 30 s) ->
2-layer MLP projector trained from scratch (Linear 256->2048, GELU, Linear 2048->2048; 2048 = Granite's hidden size) ->
spatial soft tokens prepended to the audio-token block between BSA/ESA = <|start_of_plugin|> (49157) / <|end_of_plugin|>
(49158), two reserved special tokens that Granite Speech never uses -> LoRA r=8, alpha=16, dropout 0.1 on all 40 LLM layers
(q,k,v,o,gate,up,down). The LLM's own audio encoder (conformer + Q-former projector) is frozen and receives the mono audio.
Granite Speech ships its own speech LoRA (r=64 on q,v, enabled whenever audio is present); it is merged into the frozen base
weights (W += alpha/r * B A, fp32 then bf16), so the untuned baseline = the released model with audio input.
"""
import json
import math
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import pllm_common as C

MODEL_DIR = C.OUT / 'model/granite-speech-3.3-2b@4ac2f02f'
VIEW_DIR = C.OUT / 'model/granite-speech-view-no-adapter'     # symlinks to MODEL_DIR without adapter files (no extra disk)
BSA, ESA, AUDIO, EOS = 49157, 49158, 49159, 0
SPATIAL_PH = -7                                                 # internal placeholder id, never looked up
LORA_TARGETS = r'.*model\.layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'


def make_view():
    VIEW_DIR.mkdir(parents=True, exist_ok=True)
    for p in MODEL_DIR.iterdir():
        if p.name.startswith('adapter_') or p.name.endswith('.done') or p.name == 'sha256.txt':
            continue
        q = VIEW_DIR / p.name
        if not q.exists():
            q.symlink_to(p)


class Projector(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256, 2048), nn.GELU(), nn.Linear(2048, 2048))

    def forward(self, x):
        return self.net(x)


def merge_speech_adapter(model):
    from safetensors import safe_open
    cfg = json.loads((MODEL_DIR / 'adapter_config.json').read_text())
    scale = cfg['lora_alpha'] / cfg['r']
    f = safe_open(str(MODEL_DIR / 'adapter_model.safetensors'), 'pt')
    keys = sorted(k for k in f.keys() if k.endswith('lora_A.weight'))
    sd = dict(model.named_parameters())
    for ka in keys:
        base = ka.replace('.lora_A.weight', '.weight')
        A = f.get_tensor(ka).double()
        B = f.get_tensor(ka.replace('lora_A', 'lora_B')).double()
        W = sd[base]
        with torch.no_grad():
            W.copy_((W.double() + scale * (B @ A).to(W.device)).to(W.dtype))
    return dict(merged_modules=len(keys), scale=scale, r=cfg['r'], targets=cfg['target_modules'])


def load(device='cuda', lora=False, lora_dropout=0.1):
    from transformers import AutoTokenizer, GraniteSpeechForConditionalGeneration
    from transformers.models.granite_speech.feature_extraction_granite_speech import GraniteSpeechFeatureExtractor
    make_view()
    model = GraniteSpeechForConditionalGeneration.from_pretrained(str(VIEW_DIR), torch_dtype=torch.bfloat16)
    info = merge_speech_adapter(model)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(str(VIEW_DIR))
    fe = GraniteSpeechFeatureExtractor.from_pretrained(str(VIEW_DIR))
    assert tok.convert_ids_to_tokens([BSA, ESA, AUDIO, EOS]) == ['<|start_of_plugin|>', '<|end_of_plugin|>', '<|audio|>',
                                                                 '<|end_of_text|>']
    proj = None
    if lora:
        from peft import LoraConfig, inject_adapter_in_model
        cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=lora_dropout, target_modules=LORA_TARGETS, bias='none')
        inject_adapter_in_model(cfg, model.language_model)
        for n, p in model.language_model.named_parameters():
            if 'lora_' in n:
                p.data = p.data.float()
                p.requires_grad_(True)
        proj = Projector().to(device)
    return model, tok, fe, proj, info


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.language_model.state_dict().items() if 'lora_' in k}


def load_lora_state(model, sd):
    missing = model.language_model.load_state_dict(sd, strict=False)
    assert not missing.unexpected_keys, missing.unexpected_keys[:3]
    n_lora = sum(1 for k in model.language_model.state_dict() if 'lora_' in k)
    assert n_lora == len(sd), (n_lora, len(sd))


# ------------------------------------------------------------------------------------------------------------- inputs
def prompt_ids(tok, system, user, n_audio, spatial):
    msgs = [{'role': 'system', 'content': system}, {'role': 'user', 'content': '<|audio|>' + user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    ids = tok(text, add_special_tokens=False)['input_ids']
    assert ids.count(AUDIO) == 1
    p = ids.index(AUDIO)
    mid = ([BSA] + [SPATIAL_PH] * C.N_SPATIAL + [ESA] if spatial else []) + [AUDIO] * n_audio
    return ids[:p] + mid + ids[p + 1:]


def answer_ids(tok, answer):
    return tok(answer, add_special_tokens=False)['input_ids'] + [EOS]


@torch.no_grad()
def audio_embeds(model, fe, mono, device):
    feats = fe([torch.from_numpy(np.ascontiguousarray(mono, dtype=np.float32))], device=device)
    x = feats['input_features'].to(device=device, dtype=model.dtype)
    a = model.get_audio_features(x)                                   # (1, n, 2048)
    n = int(feats['audio_embed_sizes'][0])
    return a[0, :n]


def build_embeds(model, proj, ids, aud, spatial):
    """ids: list[int] with SPATIAL_PH / AUDIO placeholders; aud (n_audio, 2048); spatial (188, 256) float32 tensor or None."""
    dev = aud.device
    t = torch.tensor(ids, device=dev)
    sp_mask, au_mask = t == SPATIAL_PH, t == AUDIO
    look = torch.where(sp_mask | au_mask, torch.zeros_like(t), t)
    x = model.language_model.get_input_embeddings()(look)              # (L, 2048) bf16
    x = x.masked_scatter(au_mask[:, None], aud.to(x.dtype))
    if spatial is not None:
        with torch.autocast('cuda', dtype=torch.bfloat16):
            s = proj(spatial.to(dev))
        x = x.masked_scatter(sp_mask[:, None], s.to(x.dtype))
    else:
        assert not sp_mask.any()
    return x


# ------------------------------------------------------------------------------------------------------- data access
class Store:
    """Spatial-token store of one split (emb-<split>.npy, index-<split>.json) and the specs."""

    def __init__(self, split):
        self.split = split
        self.E = np.load(C.OUT / f'data/emb-{split}.npy', mmap_mode='r')
        self.index = json.loads((C.OUT / f'data/index-{split}.json').read_text())
        self.scenes = {}
        for line in (C.OUT / f'data/specs-{split}.jsonl').read_text().splitlines():
            sc = json.loads(line)
            self.scenes[sc['id']] = sc
        self.mrir = None
        self.rsl_mono = None
        if split == 'rsl':
            z = np.load(C.OUT / 'data/rsl-mono.npz')
            offs = np.cumsum(np.concatenate([[0], z['lens']]))
            self.rsl_mono = {k: z['data'][offs[i]:offs[i + 1]] for i, k in enumerate(z['keys'].tolist())}
        if (C.OUT / f'data/mrir-{split}.npz').exists():
            z = np.load(C.OUT / f'data/mrir-{split}.npz')
            offs = np.cumsum(np.concatenate([[0], z['lens']]))
            self.mrir = {k: z['data'][offs[i]:offs[i + 1]].astype(np.float64) * float(z['scale'][i])
                         for i, k in enumerate(z['keys'].tolist())}

    def spatial(self, sid):
        r = self.index[sid]
        e = np.asarray(self.E[r['offset']: r['offset'] + r['K'] + 1], dtype=np.float32)
        out = np.repeat(e[-1:], C.N_SPATIAL, axis=0)                   # all-zero-window embedding for the 30 s padding
        out[:r['K']] = e[:-1]
        return torch.from_numpy(out)

    def dry_mono(self, sid):
        """Training input (Sec. 3.3): the original mono LibriSpeech segments, concatenated; dropped speakers are silent."""
        sc = self.scenes[sid]
        x = np.zeros(sc['n_samples'], np.float32)
        for s in sc['sources']:
            if not s['dropped']:
                x[s['start']: s['start'] + s['n']] = read_flac(s['utt'], s['n'])
        return x

    def eval_mono(self, sid, gain_db=10.0):
        """Evaluation input (Sec. 4.2): mean of all 8 channels + 10 dB = sum_k conv(dry_k, gain_k * mean_c RIR_kc)."""
        from scipy.signal import fftconvolve
        sc = self.scenes[sid]
        N = sc['n_samples']
        if self.rsl_mono is not None:                                   # RSL2019: mean of MIC1-4 at 16 kHz, + 10 dB
            x = np.zeros(N, np.float64)
            for s in sc['sources']:
                if not s['dropped']:
                    y = self.rsl_mono[s['member']][: s['n']].astype(np.float64) / 32768.0
                    x[s['start']: s['start'] + len(y)] = y
            return (x * 10 ** (gain_db / 20)).astype(np.float32)
        x = np.zeros(N, np.float64)
        j = 0
        for s in sc['sources']:
            if s['dropped']:
                continue
            h = self.mrir[f'{sid}/{j}']
            j += 1
            y = fftconvolve(read_flac(s['utt'], s['n']).astype(np.float64), h)[: N - s['start']]
            x[s['start']: s['start'] + len(y)] += y
        return (x * 10 ** (gain_db / 20)).astype(np.float32)


def read_flac(path, n):
    import soundfile as sf
    x, fs = sf.read(str(C.LIBRI / path), dtype='float32')
    assert fs == C.FS
    return x[:n] if len(x) >= n else np.concatenate([x, np.zeros(n - len(x), np.float32)])


def cap_memory(gib=11.0):
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(gib * 2 ** 30 / total)
    return total
