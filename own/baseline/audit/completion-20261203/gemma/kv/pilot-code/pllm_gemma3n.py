"""PhaseCoder spatial tokens in Gemma 3n - the paper's integration (arXiv v2 Sec. 3.3), built on transformers 4.55 Gemma3n classes.

STATUS: "ARCHITECTURE IMPLEMENTED (random tiny Gemma3n, no official weights)". google/gemma-3n-E4B-it is licence-gated (HTTP 403);
nothing here downloads or reads Gemma weights, configs or the tokenizer. `verify` builds a TINY randomly initialised
Gemma3nForConditionalGeneration from the library's config classes (real Gemma 3n token-id layout and audio front end, shrunk
widths/depths) and checks the integration end to end.

Integration (paper -> code):
  * frozen: Gemma 3n weights (text decoder, embeddings incl. per-layer embeddings, audio tower = USM conformer, audio embedder,
    vision tower), PhaseCoder-6M (offline tokens); trainable: spatial projector (from scratch) + LoRA r=8 a=16 p=0.1 on the decoder
    (v2 tex L300-L309; figure model_architecture_v2.pdf: LoRA + spatial Projection = trainable, the rest frozen)
  * projector: Linear(256 -> D) + GELU + Linear(D -> D), D = text hidden size (2048 for E4B/E2B)
  * sequence (tex L304-L306): ... \\n\\n [BSA][S1..S188][ESA][<boa>][A1..A188][<eoa>] \\n\\n ... ; the processor's audio expansion is
    "\\n\\n<boa><audio>x188<eoa>\\n\\n", the spatial block is inserted directly before <boa>
  * spatial soft tokens: placeholder id inside the vision soft-token range (>= vocab_size_per_layer_input, never emitted by the
    processor) -> per-layer (PLE) input = token 0, exactly as Gemma 3n treats its audio/image soft tokens; the main embedding is
    replaced by the projector output just before the decoder (forward pre-hook on model.language_model)
  * BSA/ESA: two unused vocabulary entries (paper); real ids must be read from the official tokenizer (<unused0>/<unused1>
    assumed); here placeholder ids 7 / 8
  * attention: Gemma 3n's own causal / sliding-window causal masks (paper silent; the library has no bidirectional
    multimodal mask for Gemma 3n); padding via attention_mask
  * labels: -100 everywhere except the answer tokens and the closing <end_of_turn> (tex L311 "loss ... on the provided QA-pair
    answers")
Run: env/dixtral-gpu/bin/python -I -B pllm_gemma3n.py verify   (CPU; writes gemma/verify-tiny-gemma3n.json)
     env/dixtral-gpu/bin/python -I -B pllm_gemma3n.py count    (meta-device parameter counts of the real E4B/E2B configs)
"""
import copy
import hashlib
import fcntl
import json
import math
import os
import random
import warnings
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402
import pllm_gemma_run as R  # noqa: E402
from pllm_model import Store  # shared audio/spatial input reader

GD = C.OUT / 'gemma'
BSA_ID, ESA_ID = 7, 8                      # stand-ins for two <unusedN> tokens (resolve with the official tokenizer)
SPATIAL_PH = 262_144 + 100                 # vision soft-token range, never emitted by the Gemma3n processor
BOS, PAD = 2, 0
SOT, EOT = 105, 106                        # Gemma <start_of_turn>/<end_of_turn> ids assumed (resolve with the official tokenizer)
LORA_TARGETS = r'.*layers\.\d+\.(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj)$'


def _stub_vision():
    """timm is not installed and the paper does not use images: the vision tower is replaced by a stub module."""
    import transformers.models.gemma3n.modeling_gemma3n as mg
    orig = mg.AutoModel.from_config

    class _Stub(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.config = cfg

    def from_config(config, *a, **k):
        if type(config).__name__ == 'Gemma3nVisionConfig':
            return _Stub(config)
        return orig(config, *a, **k)
    mg.AutoModel.from_config = from_config


def _fix_placeholder_mask():
    """transformers 4.55.0 bug: Gemma3nModel.get_placeholder_mask(input_ids, inputs_embeds, image_features, audio_features) has no
    defaults, but forward() calls it with only audio_features= (audio path) or only image_features= (image path), so every audio
    input raises TypeError. In-process fix: the same function with both feature arguments defaulting to None (no numerical
    change; library files untouched)."""
    import transformers.models.gemma3n.modeling_gemma3n as mg
    orig = mg.Gemma3nModel.get_placeholder_mask
    if getattr(orig, '_pllm_fixed', False):
        return
    def fixed(self, input_ids, inputs_embeds, image_features=None, audio_features=None):
        return orig(self, input_ids, inputs_embeds, image_features, audio_features)
    fixed._pllm_fixed = True
    mg.Gemma3nModel.get_placeholder_mask = fixed


def tiny_config(hidden=64):
    from transformers import Gemma3nAudioConfig, Gemma3nConfig, Gemma3nTextConfig, Gemma3nVisionConfig
    text = Gemma3nTextConfig(hidden_size=hidden, hidden_size_per_layer_input=16, intermediate_size=128, num_hidden_layers=6,
                             num_attention_heads=2, num_key_value_heads=1, head_dim=32, num_kv_shared_layers=2, laurel_rank=8,
                             activation_sparsity_pattern=(0.95, 0.95, 0.0, 0.0, 0.0, 0.0), sliding_window=64,
                             layer_types=['sliding_attention', 'full_attention'] * 3,
                             max_position_embeddings=4096)
    audio = Gemma3nAudioConfig(hidden_size=hidden, conf_num_hidden_layers=2, conf_num_attention_heads=2,
                               sscp_conv_channel_size=(16, 8))
    vision = Gemma3nVisionConfig(hidden_size=hidden)
    return Gemma3nConfig(text_config=text.to_dict(), audio_config=audio.to_dict(), vision_config=vision.to_dict())


class Projector(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(256, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, x):
        return self.net(x)


class SpatialGemma3n:
    """Gemma3nForConditionalGeneration + spatial projector + LoRA; spatial soft tokens scattered by a pre-hook."""

    def __init__(self, model, lora=True):
        self.model = model
        d = model.config.text_config.hidden_size
        self.proj = Projector(d)
        for p in model.parameters():
            p.requires_grad_(False)
        if lora:
            from peft import LoraConfig, inject_adapter_in_model
            inject_adapter_in_model(LoraConfig(r=8, lora_alpha=16, lora_dropout=0.1, target_modules=LORA_TARGETS, bias='none'),
                                    model.model.language_model)
            for n, p in model.model.language_model.named_parameters():
                if 'lora_' in n:
                    p.requires_grad_(True)
        self._spatial = None
        self.hook_calls = 0
        model.model.language_model.register_forward_pre_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs):
        if self._spatial is None:
            return None
        mask, feats = self._spatial                       # mask (B, L) bool; feats (n_spatial_total, D)
        x = kwargs['inputs_embeds']
        if x.shape[1] != mask.shape[1]:                   # cached decoding steps (1 new token): nothing to scatter
            return None
        kwargs['inputs_embeds'] = x.masked_scatter(mask.unsqueeze(-1).to(x.device), feats.to(x.dtype))
        self.hook_calls += 1
        return args, kwargs

    def forward(self, input_ids, attention_mask, input_features, input_features_mask, spatial, labels=None, position_ids=None):
        """spatial: (B, 188, 256) PhaseCoder embeddings (or None = no spatial scatter, for the hook check)."""
        if spatial is not None:
            mask = input_ids == SPATIAL_PH
            assert int(mask.sum(1).min()) == C.N_SPATIAL == int(mask.sum(1).max())
            self._spatial = (mask, self.proj(spatial).reshape(-1, self.proj.net[-1].out_features))
        try:
            return self.model(input_ids=input_ids, attention_mask=attention_mask, input_features=input_features,
                              input_features_mask=input_features_mask, labels=labels, position_ids=position_ids)
        finally:
            self._spatial = None


def build_ids(rng, n_system, n_user, n_answer, n_audio=188):
    """Gemma 3n chat layout (system text prepended to the first user turn), synthetic text ids (tokenizer is gated)."""
    t = lambda n: rng.integers(10, 255_000, size=n).tolist()
    prompt = ([BOS, SOT] + t(2) + t(n_system) + t(2) + [BSA_ID] + [SPATIAL_PH] * C.N_SPATIAL + [ESA_ID]
              + [256_000] + [262_273] * n_audio + [262_272] + t(2) + t(n_user) + [EOT] + t(1) + [SOT] + t(2))
    answer = t(n_answer) + [EOT]
    return prompt, answer


def cmd_verify():
    torch.manual_seed(0)
    _stub_vision()
    _fix_placeholder_mask()
    from transformers import Gemma3nForConditionalGeneration
    from transformers.models.gemma3n.feature_extraction_gemma3n import Gemma3nAudioFeatureExtractor
    import pllm_model as M
    cfg = tiny_config()
    base = Gemma3nForConditionalGeneration(cfg).float().eval()
    S = SpatialGemma3n(base, lora=True)
    S.proj.train()
    rep = {'status': 'ARCHITECTURE IMPLEMENTED (random tiny Gemma3n, no official weights)', 'config': {
        'text': {k: cfg.text_config.to_dict()[k] for k in ('hidden_size', 'num_hidden_layers', 'vocab_size',
                                                             'vocab_size_per_layer_input', 'num_kv_shared_layers', 'layer_types')},
        'audio': {k: cfg.audio_config.to_dict()[k] for k in ('hidden_size', 'conf_num_hidden_layers', 'input_feat_size',
                                                               'vocab_offset')},
        'token_ids': dict(boa=cfg.boa_token_id, eoa=cfg.eoa_token_id, audio=cfg.audio_token_id, BSA=BSA_ID, ESA=ESA_ID,
                          spatial_placeholder=SPATIAL_PH, audio_soft_tokens_per_image=cfg.audio_soft_tokens_per_image)}}
    # real inputs from the PLLM synthetic test split (mono = mean of channels + 10 dB; PhaseCoder-6M spatial tokens)
    store = M.Store('test')
    sids = ['test-t3-0000', 'test-t1-0001']
    fe = Gemma3nAudioFeatureExtractor()
    monos = [store.eval_mono(s) for s in sids]
    feats = fe(monos, sampling_rate=16000, return_tensors='pt', padding='max_length', max_length=480000, truncation=True)
    spatial = torch.stack([store.spatial(s) for s in sids])
    rng = np.random.default_rng(0)
    seqs = [build_ids(rng, 420, 14, 120), build_ids(rng, 380, 9, 60)]
    L = max(len(p) + len(a) for p, a in seqs)
    ids = torch.full((2, L), PAD, dtype=torch.long)
    am = torch.zeros((2, L), dtype=torch.long)
    lab = torch.full((2, L), -100, dtype=torch.long)
    for b, (p, a) in enumerate(seqs):                     # left padding
        s = L - len(p) - len(a)
        ids[b, s:] = torch.tensor(p + a)
        am[b, s:] = 1
        lab[b, s + len(p):] = torch.tensor(a)
    in_f = feats['input_features'].float()
    in_m = feats['input_features_mask'].bool()
    rep['shapes'] = dict(input_ids=list(ids.shape), input_features=list(in_f.shape), input_features_mask=list(in_m.shape),
                         spatial_in=list(spatial.shape), n_spatial_per_example=[int(x) for x in (ids == SPATIAL_PH).sum(1)],
                         n_audio_per_example=[int(x) for x in (ids == cfg.audio_token_id).sum(1)],
                         bsa_before_spatial=[bool(ids[b][(ids[b] == SPATIAL_PH).nonzero()[0, 0] - 1] == BSA_ID) for b in range(2)],
                         esa_then_boa=[bool(ids[b][(ids[b] == ESA_ID).nonzero()[0, 0] + 1] == cfg.boa_token_id) for b in range(2)])
    with torch.no_grad():
        af, amask = base.model.get_audio_features(in_f, ~in_m)
    rep['shapes']['audio_tower_tokens'] = list(af.shape)
    # forward + backward on ONE unpadded example (training layout: batch 1 x 8 accumulation, paper tex L311)
    b0 = 0
    s0 = int((am[b0] == 0).sum())
    out = S.forward(ids[b0:b0 + 1, s0:], am[b0:b0 + 1, s0:], in_f[b0:b0 + 1], in_m[b0:b0 + 1], spatial[b0:b0 + 1],
                    labels=lab[b0:b0 + 1, s0:])
    out.loss.backward()
    def grad_sets():
        tr = {n for n, p in base.named_parameters() if p.requires_grad} | {'proj.' + n for n, _ in S.proj.named_parameters()}
        allp = list(base.named_parameters()) + [('proj.' + n, p) for n, p in S.proj.named_parameters()]
        nz = {n for n, p in allp if p.grad is not None and bool(torch.isfinite(p.grad).all()) and float(p.grad.abs().sum()) > 0}
        nan = {n for n, p in allp if p.grad is not None and not bool(torch.isfinite(p.grad).all())}
        anyg = {n for n, p in allp if p.grad is not None}
        return tr, nz, nan, anyg
    trainable, with_grad, nan_grad, any_grad = grad_sets()
    lora_a_zero = sorted(n for n in trainable if 'lora_A' in n and n not in with_grad)
    rep['forward_backward'] = dict(
        layout='single unpadded example', loss=float(out.loss), logits=list(out.logits.shape), hook_calls=S.hook_calls,
        trainable_tensors=len(trainable), tensors_with_finite_nonzero_grad=len(with_grad), tensors_with_nan_grad=len(nan_grad),
        grad_only_on_trainable=any_grad <= trainable, frozen_tensors_with_grad=sorted(any_grad - trainable)[:5],
        projector_grad=all(f'proj.{n}' in with_grad for n, _ in S.proj.named_parameters()),
        lora_modules=sum(1 for n, m in base.model.language_model.named_modules() if n.endswith('lora_A')),
        lora_B_with_grad=sum(1 for n in with_grad if 'lora_B' in n),
        lora_A_zero_grad_expected_at_init=len(lora_a_zero),
        lora_B_without_grad=sorted(n.replace('model.language_model.', '') for n in trainable if 'lora_B' in n and n not in with_grad),
        kv_shared_layers=list(range(cfg.text_config.num_hidden_layers - cfg.text_config.num_kv_shared_layers,
                                    cfg.text_config.num_hidden_layers)),
        trainable_params=int(sum(p.numel() for p in base.parameters() if p.requires_grad) + sum(p.numel() for p in S.proj.parameters())),
        frozen_params=int(sum(p.numel() for p in base.parameters() if not p.requires_grad)),
        audio_tower_frozen=all(not p.requires_grad for p in base.model.audio_tower.parameters()),
        embed_audio_frozen=all(not p.requires_grad for p in base.model.embed_audio.parameters()),
        note='LoRA B is zero-initialised, so LoRA A receives zero gradient at step 0 by construction (standard LoRA)')
    # padded batches: right padding gives finite gradients; left padding gives NaN gradients (fully masked pad query rows)
    def pad_batch(side):
        L2 = ids.shape[1]
        ids2 = torch.full_like(ids, PAD)
        am2 = torch.zeros_like(am)
        lab2 = torch.full_like(lab, -100)
        for b in range(2):
            n = int(am[b].sum())
            src = slice(L2 - n, L2)
            dst = slice(0, n) if side == 'right' else slice(L2 - n, L2)
            ids2[b, dst], am2[b, dst], lab2[b, dst] = ids[b, src], am[b, src], lab[b, src]
        return ids2, am2, lab2
    pad_res = {}
    for side in ('right', 'left'):
        base.zero_grad(set_to_none=True)
        S.proj.zero_grad(set_to_none=True)
        i2, a2, l2 = pad_batch(side)
        o_p = S.forward(i2, a2, in_f, in_m, spatial, labels=l2)
        o_p.loss.backward()
        _, nz, nanp, _ = grad_sets()
        pad_res[side] = dict(loss=float(o_p.loss), finite_logits=bool(torch.isfinite(o_p.logits).all()),
                             tensors_with_finite_nonzero_grad=len(nz), tensors_with_nan_grad=len(nanp))
    rep['padded_batch_backward'] = pad_res
    rep['padded_batch_backward']['conclusion'] = ('train with batch 1 (paper) or RIGHT padding; LEFT-padded batches give NaN '
                                                  'gradients in transformers 4.55 Gemma3n (generation-only left padding is fine)')
    base.zero_grad(set_to_none=True)
    S.proj.zero_grad(set_to_none=True)
    # label mask: HF loss == manual CE over answer tokens only; labels outside the answer are ignored
    S.proj.eval()
    base.eval()
    with torch.no_grad():
        o = S.forward(ids, am, in_f, in_m, spatial, labels=lab)
        lg = o.logits.float()
        sl, st = lg[:, :-1], lab[:, 1:]
        keep = st != -100
        manual = torch.nn.functional.cross_entropy(sl[keep], st[keep])
        n_ans = int(keep.sum())
        lab2 = lab.clone()
        lab2[:, :5] = -100                                 # untouched (already -100) prompt labels
        o2 = S.forward(ids, am, in_f, in_m, spatial, labels=lab2)
        lab3 = lab.clone()
        j = int((lab3[0] != -100).nonzero()[0, 0])
        lab3[0, j] = (lab3[0, j] + 1) % 255_000            # change one answer label -> loss must change
        o3 = S.forward(ids, am, in_f, in_m, spatial, labels=lab3)
        # spatial tokens matter: different spatial embeddings change the answer logits; no scatter changes them too
        o4 = S.forward(ids, am, in_f, in_m, spatial.flip(0), labels=lab)
        o5 = S.forward(ids, am, in_f, in_m, None, labels=lab)
        ans = lab[:, 1:] != -100
        d_sp = float((o4.logits[:, :-1][ans] - o.logits[:, :-1][ans]).abs().max())
        d_none = float((o5.logits[:, :-1][ans] - o.logits[:, :-1][ans]).abs().max())
        # causality: changing the audio (after the spatial block) must not change hidden states at spatial positions
        sp_pos = (ids == SPATIAL_PH)
        S._spatial = None
        h_a = _hidden_at(S, ids, am, in_f, in_m, spatial)
        h_b = _hidden_at(S, ids, am, in_f.flip(1), in_m, spatial)
        d_causal_spatial = float((h_a[sp_pos] - h_b[sp_pos]).abs().max())
        aud_pos = ids == cfg.audio_token_id
        d_audio_pos = float((h_a[aud_pos] - h_b[aud_pos]).abs().max())
        # left padding: example 1 alone (no padding) == example 1 inside the padded batch
        b = 1
        s = int((am[b] == 0).sum())
        o_single = S.forward(ids[b:b + 1, s:], am[b:b + 1, s:], in_f[b:b + 1], in_m[b:b + 1], spatial[b:b + 1], labels=lab[b:b + 1, s:])
        d_pad = float((o_single.logits[0] - o.logits[b, s:]).abs().max())
        pos = (am.cumsum(1) - 1).clamp(min=0)
        o_pos = S.forward(ids, am, in_f, in_m, spatial, labels=lab, position_ids=pos)
        d_pad_pos = float((o_single.logits[0] - o_pos.logits[b, s:]).abs().max())
    rep['label_mask'] = dict(hf_loss=float(o.loss), manual_answer_ce=float(manual), equal=abs(float(o.loss) - float(manual)) < 1e-5,
                             answer_tokens=n_ans, loss_unchanged_when_prompt_labels_masked=abs(float(o2.loss) - float(o.loss)) < 1e-6,
                             loss_changes_with_answer_label=abs(float(o3.loss) - float(o.loss)) > 1e-6)
    rep['spatial_path'] = dict(max_answer_logit_change_other_scene=d_sp, max_answer_logit_change_no_scatter=d_none,
                               spatial_tokens_influence_answer=d_sp > 0 and d_none > 0)
    rep['masks'] = dict(causal_spatial_hidden_change_when_audio_changes=d_causal_spatial,
                        audio_hidden_change_when_audio_changes=d_audio_pos,
                        causal_ok=d_causal_spatial == 0.0 and d_audio_pos > 0,
                        left_padding_max_logit_diff=d_pad, left_padding_max_logit_diff_with_position_ids=d_pad_pos,
                        left_padding_ok=min(d_pad, d_pad_pos) < 1e-3,
                        attention='Gemma3n causal (full) + sliding-window causal masks from the library')
    rep['ok'] = all([rep['forward_backward']['grad_only_on_trainable'], rep['forward_backward']['projector_grad'],
                     rep['forward_backward']['tensors_with_nan_grad'] == 0, rep['forward_backward']['lora_B_with_grad'] > 0,
                     rep['padded_batch_backward']['right']['tensors_with_nan_grad'] == 0,
                     rep['forward_backward']['audio_tower_frozen'], rep['label_mask']['equal'],
                     rep['label_mask']['loss_unchanged_when_prompt_labels_masked'], rep['label_mask']['loss_changes_with_answer_label'],
                     rep['spatial_path']['spatial_tokens_influence_answer'], rep['masks']['causal_ok'], rep['masks']['left_padding_ok'],
                     rep['shapes']['n_spatial_per_example'] == [188, 188], rep['shapes']['n_audio_per_example'] == [188, 188]])
    GD.mkdir(exist_ok=True)
    (GD / 'verify-tiny-gemma3n.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


def _hidden_at(S, ids, am, in_f, in_m, spatial):
    """Last decoder hidden states (B, L, D) with the spatial scatter active."""
    mask = ids == SPATIAL_PH
    S._spatial = (mask, S.proj(spatial).reshape(-1, S.proj.net[-1].out_features))
    try:
        out = S.model.model(input_ids=ids, attention_mask=am, input_features=in_f, input_features_mask=in_m)
    finally:
        S._spatial = None
    return out.last_hidden_state


def cmd_count():
    """Exact parameter counts of the real E4B / E2B text + audio configs on the meta device (no weights, no download)."""
    _stub_vision()
    from transformers import Gemma3nAudioConfig, Gemma3nConfig, Gemma3nForConditionalGeneration, Gemma3nTextConfig, Gemma3nVisionConfig
    res = {}
    variants = {'E4B (library default config = gemma-3n-E4B layout)': {},
                'E2B (30 layers, FFN 8192, 10 KV-shared; published layout, assumed)': dict(
                    num_hidden_layers=30, intermediate_size=8192, num_kv_shared_layers=10,
                    activation_sparsity_pattern=(0.95,) * 10 + (0.0,) * 20)}
    for name, kw in variants.items():
        text = Gemma3nTextConfig(**kw)
        cfg = Gemma3nConfig(text_config=text.to_dict(), audio_config=Gemma3nAudioConfig().to_dict(),
                            vision_config=Gemma3nVisionConfig().to_dict())
        with torch.device('meta'):
            m = Gemma3nForConditionalGeneration(cfg)
        n = lambda mod: sum(p.numel() for p in mod.parameters())
        lm = m.model.language_model
        ple = n(lm.embed_tokens_per_layer)
        emb = n(lm.embed_tokens)
        lora = 0
        for ln, mod in lm.named_modules():
            import re
            if re.match(LORA_TARGETS, ln) and hasattr(mod, 'in_features'):
                lora += 8 * (mod.in_features + mod.out_features)
        res[name] = dict(text_total=n(lm), per_layer_embeddings=ple, token_embeddings=emb, text_core=n(lm) - ple - emb,
                         audio_tower=n(m.model.audio_tower), embed_audio=n(m.model.embed_audio), embed_vision=n(m.model.embed_vision),
                         lm_head_tied=True, lora_r8_params=lora,
                         projector_params=256 * 2048 + 2048 + 2048 * 2048 + 2048,
                         vision_tower='stubbed (timm missing); MobileNet-V5 ~0.3B per Google (not counted)')
    (GD / 'gemma3n-param-counts.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


# ===================================================================================== train / eval (licence-day entry points)
class ByteTok:
    """Stand-in tokenizer for the TINY dry run only (the Gemma tokenizer is gated): UTF-8 bytes -> ids 300..555."""
    def encode(self, text):
        return [300 + b for b in text.encode('utf-8')]

    def decode(self, ids):
        return bytes([i - 300 for i in ids if 300 <= i < 556]).decode('utf-8', 'replace')


class CPUEmbedding(nn.Module):
    """Frozen per-layer embedding table kept in CPU RAM (Gemma 3n PLE): lookup on CPU, result moved to the GPU."""
    def __init__(self, emb, device):
        super().__init__()
        self.emb = emb.to('cpu')
        self.device = device

    def forward(self, ids):
        return self.emb(ids.to('cpu')).to(self.device)


def load_backbone(model_dir, device, ple_on_cpu):
    if model_dir == "tiny":
        _stub_vision()
    _fix_placeholder_mask()
    from transformers import AutoTokenizer, Gemma3nForConditionalGeneration
    from transformers.models.gemma3n.feature_extraction_gemma3n import Gemma3nAudioFeatureExtractor
    if model_dir == 'tiny':
        torch.manual_seed(0)
        model, tok = Gemma3nForConditionalGeneration(tiny_config()).float(), ByteTok()
        ids = dict(bsa=BSA_ID, esa=ESA_ID, sot=SOT, eot=EOT, bos=BOS)
    else:
        model, loading = Gemma3nForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16, local_files_only=True, output_loading_info=True)
        if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
            raise RuntimeError(f"Checkpoint loading disagreement: {loading}")
        tok = AutoTokenizer.from_pretrained(model_dir)
        conv = tok.convert_tokens_to_ids
        ids = dict(bsa=conv('<unused0>'), esa=conv('<unused1>'), sot=conv('<start_of_turn>'), eot=conv('<end_of_turn>'),
                   bos=tok.bos_token_id)
        assert all(isinstance(v, int) and v != tok.unk_token_id for v in ids.values()), ids
    if ple_on_cpu:
        lm = model.model.language_model
        # Module.to recurses over registered children. Keep the table outside that
        # traversal, then register its CPU lookup wrapper for normal state_dict use.
        ple = lm.embed_tokens_per_layer
        del lm.embed_tokens_per_layer
        try:
            model.to(device)
        finally:
            lm.embed_tokens_per_layer = CPUEmbedding(ple, device)
    else:
        model.to(device)
    return model, tok, Gemma3nAudioFeatureExtractor(), ids


def encode_example(tok, ids, system, user, answer):
    """Gemma 3n turn layout: <bos><start_of_turn>user\n{system}\n\n{BSA S*188 ESA <boa> A*188 <eoa>}\n\n{user}<end_of_turn>\n
    <start_of_turn>model\n{answer}<end_of_turn> (system text merged into the first user turn, as Gemma chat templates do)."""
    enc = tok.encode if isinstance(tok, ByteTok) else (lambda t: tok(t, add_special_tokens=False)['input_ids'])
    prompt = ([ids['bos'], ids['sot']] + enc('user\n' + system + '\n\n') + [ids['bsa']] + [SPATIAL_PH] * C.N_SPATIAL +
              [ids['esa'], 256_000] + [262_273] * 188 + [262_272] + enc('\n\n' + user) + [ids['eot']] + enc('\n') +
              [ids['sot']] + enc('model\n'))
    return prompt, (enc(answer) + [ids['eot']] if answer is not None else None)


def features(fe, mono):
    f = fe([mono], sampling_rate=16000, return_tensors='pt', padding='max_length', max_length=480000, truncation=True)
    return f['input_features'], f['input_features_mask'].bool()


def _training_rng(device):
    kind, keys, pos, has_gauss, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(kind, keys.tolist(), pos, has_gauss, cached), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def _restore_training_rng(rng, device):
    random.setstate(rng['python'])
    np.random.set_state(rng['numpy'])
    torch.set_rng_state(rng['cpu'])
    if device.type == 'cuda' and rng['cuda'] is not None:
        torch.cuda.set_rng_state(rng['cuda'], device)


def _save_training_checkpoint(path, payload, directory_fd):
    # The output-directory lock also serializes use of this same-filesystem scratch path.
    scratch = path.with_suffix('.pt.tmp')
    try:
        with scratch.open('wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(scratch, path)
        os.fsync(directory_fd)
    finally:
        scratch.unlink(missing_ok=True)


def cmd_train(argv):
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True, help="'tiny' (random, dry run) or the downloaded gemma-3n directory")
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--ple-on-cpu', action='store_true')
    ap.add_argument('--licensed', action='store_true')
    ap.add_argument('--plan', default=str(C.OUT / 'plan.json'))
    ap.add_argument('--max-steps', type=int, default=0, help='stop after N optimizer steps (dry run)')
    ap.add_argument('--max-minutes', type=float, default=55.0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    t_start = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.licensed:
        R.preflight('train', out)
    directory_fd = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(directory_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _train(a, out, directory_fd, t_start)
    finally:
        os.close(directory_fd)


def _train(a, out, directory_fd, t_start):
    import time
    import pllm_model as M
    import pllm_train as T

    device = torch.device(a.device)
    plan = json.loads(Path(a.plan).read_text())
    ck = out / 'resume.pt'
    saved = torch.load(ck, map_location='cpu', weights_only=False) if ck.exists() else None
    revision = R.revision(a.model_dir) if a.licensed else None
    if saved is None and (out / 'train.jsonl').exists() and (out / 'train.jsonl').stat().st_size:
        raise ValueError('training log exists without its checkpoint')
    training_identity = None
    if a.licensed:
        assets = ['prompts-appendixD.json', 'specs-train.jsonl', 'index-train.json', 'emb-train.npy']
        scripts = ['sharing.py', 'pllm_gemma3n.py', 'pllm_gemma_run.py', 'pllm_train.py', 'pllm_common.py', 'pllm_model.py']
        identity = dict(run=str(out.resolve()), revision=revision, snapshot=R.sha(Path(a.model_dir)/'licensed-snapshot.json'),
                        plan=plan, train_speech=R.speech_digest('train'),
                        assets={p:R.sha(C.OUT/'data'/p) for p in assets},
                        scripts={p:R.sha(Path(__file__).parent/p) for p in scripts})
        manifest_bytes = R.encoded(identity)
        training_identity = hashlib.sha256(manifest_bytes).hexdigest()
        if saved is not None and saved.get('training_identity') != training_identity:
            raise ValueError('checkpoint differs from the training run manifest')
        R.install(out/'run.json', manifest_bytes)
    if saved is not None:
        if a.licensed and (saved.get('revision') != revision or saved.get('plan') != plan):
            raise ValueError('checkpoint belongs to a different Gemma revision or plan')
        if 'plan' in saved and saved['plan'] != plan:
            raise ValueError('training plan differs from the checkpoint')
        if a.licensed and saved['log_end'] > ((out/'train.jsonl').stat().st_size if (out/'train.jsonl').exists() else 0):
            raise ValueError('missing committed training log')
        if saved['state']['done']:
            return
    random.seed(T.SEED)
    np.random.seed(T.SEED)
    torch.manual_seed(T.SEED)
    if device.type == 'cuda' and not a.licensed:
        with torch.cuda.device(device):
            M.cap_memory(11.0)
    model, tok, fe, tid = load_backbone(a.model_dir, a.device, a.ple_on_cpu)
    model.eval()  # frozen audio/vision towers, including their buffers
    S = SpatialGemma3n(model, lora=True)
    S.proj.to(device).train()
    lm = model.model.language_model
    from sharing import install
    install(lm)
    lm.train()  # enables LoRA dropout and the decoder's gradient checkpointing
    if device.type == 'cuda' or a.licensed:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    params = [p for p in model.parameters() if p.requires_grad] + list(S.proj.parameters())
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=T.LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    store = M.Store('train')
    stages = T.stage_examples(plan, T.pools(store))
    state = dict(stage=0, step_in_stage=0, global_step=0, done=False)
    if saved is not None:
        keys = {k for k, p in lm.named_parameters() if p.requires_grad}
        if keys != saved['lora'].keys():
            raise ValueError('checkpoint adapter tensors differ from the trainable language adapters')
        lm.load_state_dict(saved['lora'], strict=False)
        S.proj.load_state_dict(saved['proj'])
        opt.load_state_dict(saved['opt'])
        state = saved['state']
        if 'rng' in saved:
            _restore_training_rng(saved['rng'], device)
        else:
            warnings.warn('legacy checkpoint has no RNG state; subsequent steps use the initialized RNG streams')

    with (out / 'train.jsonl').open('a+b') as log:
        if saved is not None and 'log_end' in saved and log.tell() > saved['log_end']:
            # A crash can leave a logged step beyond the last committed optimizer state.
            log.truncate(saved['log_end'])
            log.seek(0, os.SEEK_END)

        def commit():
            # Persist a cursor pointing to the next microbatch group, including across empty stages.
            while state['stage'] < len(stages) and state['step_in_stage'] == plan['stages'][state['stage']]['steps']:
                state['stage'] += 1
                state['step_in_stage'] = 0
            state['done'] = state['stage'] == len(stages)
            log.flush()
            os.fsync(log.fileno())
            _save_training_checkpoint(ck, dict(
                lora={k: p.detach() for k, p in lm.named_parameters() if p.requires_grad},
                proj=S.proj.state_dict(), opt=opt.state_dict(), state=state, plan=plan, revision=revision, training_identity=training_identity,
                rng=_training_rng(device), log_end=log.tell()), directory_fd)
            cursor = out / 'committed-cursor.json'
            pending = cursor.with_suffix('.pending')
            pending.write_text(json.dumps(dict(state=state, training_identity=training_identity,
                                               log_end=log.tell(), revision=revision)) + '\n')
            os.replace(pending, cursor)

        if saved is None or state['stage'] == len(stages) or state['step_in_stage'] == plan['stages'][state['stage']]['steps']:
            commit()  # initial rollback point, or a legacy checkpoint sitting on a stage boundary
        del saved
        while state['stage'] < len(stages):
            st = plan['stages'][state['stage']]
            exs = stages[state['stage']]['examples']
            if (a.max_steps and state['global_step'] >= a.max_steps) or (time.time() - t_start) / 60 > a.max_minutes:
                return
            k = state['step_in_stage']
            for g in opt.param_groups:
                g['lr'] = T.LR * (1 - k / st['steps'])
            t0, losses = time.time(), []
            for j in range(T.ACCUM):
                sid, qi = exs[k * T.ACCUM + j]
                q = store.scenes[sid]['qa'][qi]
                prompt, ans = encode_example(tok, tid, C.PROMPTS[q['task']]['system'], q['user'], q['answer'])
                ids = torch.tensor([prompt + ans], device=a.device)
                lab = torch.full_like(ids, -100)
                lab[0, len(prompt):] = torch.tensor(ans, device=a.device)
                f, m = features(fe, store.dry_mono(sid))
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda' or a.licensed):
                    o = S.forward(ids, torch.ones_like(ids), f.to(a.device, model.dtype), m.to(a.device),
                                  store.spatial(sid)[None].to(a.device), labels=lab)
                if not torch.isfinite(o.loss).item():
                    raise FloatingPointError(f'Nonfinite answer loss at {sid}, question {qi}')
                (o.loss / T.ACCUM).backward()
                losses.append(o.loss.detach().item())
                del o  # release vocabulary-sized logits before the next microbatch
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise RuntimeError('Frozen Gemma parameter received a gradient')
            groups = dict(lora=[p for p in lm.parameters() if p.requires_grad],
                          projector=list(S.proj.parameters()))
            gradient_norms = {name: float(torch.linalg.vector_norm(torch.stack([
                p.grad.detach().norm() for p in tensors if p.grad is not None])))
                for name, tensors in groups.items()}
            preclip = float(torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True))
            with torch.no_grad():
                previous = {name: [p.detach().clone() for p in tensors] for name, tensors in groups.items()}
                opt.step()
                update_norms = {name: float(torch.linalg.vector_norm(torch.stack([
                    (p - old).norm() for p, old in zip(tensors, previous[name], strict=True)])))
                    for name, tensors in groups.items()}
                del previous
            if not np.isfinite(list(update_norms.values())).all():
                raise FloatingPointError('Nonfinite adapter update')
            opt.zero_grad(set_to_none=True)
            state['step_in_stage'] += 1
            state['global_step'] += 1
            row = dict(step=state['global_step'], stage=state['stage'] + 1, loss=float(np.mean(losses)),
                       examples=exs[k*T.ACCUM:(k+1)*T.ACCUM], preclip_grad_l2=preclip,
                       parameter_delta_l2=update_norms, grad_l2=gradient_norms,
                       sec=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated(device) / 2 ** 30
                       if device.type == 'cuda' else None)
            log.write((json.dumps(row) + '\n').encode())
            commit()


class RotationStore(Store):
    """Load the registered Store inputs once for the supplemental rows."""

    def __init__(self, split, scenes):
        self.split = split
        self.scenes = scenes
        self.E = np.load(C.OUT / f'data/emb-{split}.npy', mmap_mode='r')
        self.index = json.loads((C.OUT / f'data/index-{split}.json').read_text())
        self.rsl_mono = self.mrir = None
        name = 'rsl-mono' if split == 'rsl' else 'mrir-test'
        with np.load(C.OUT / f'data/{name}.npz') as archive:
            # Reading an NPZ member inside a per-clip comprehension decompresses it once per clip.
            keys = archive['keys'].tolist()
            blocks = np.split(archive['data'], np.cumsum(archive['lens'])[:-1])
            if split == 'rsl':
                self.rsl_mono = dict(zip(keys, blocks))
            else:
                self.mrir = {key: block.astype(np.float64) * scale
                             for key, block, scale in zip(keys, blocks, archive['scale'])
                             if key.rsplit('/', 1)[0] in scenes}


def cmd_eval(argv):
    import argparse
    import pllm_model as M
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--ple-on-cpu', action='store_true')
    ap.add_argument('--ckpt', default='', help='trained resume.pt (omit = untuned Gemma baseline without spatial tokens)')
    ap.add_argument('--licensed', action='store_true')
    ap.add_argument('--checkpoint-sha')
    ap.add_argument('--condition', choices=R.CONDITIONS + R.rotation.PAIR)
    ap.add_argument('--split', default='test')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--offset', type=int, default=0, help='chunked evaluation: items[offset:offset+limit]')
    ap.add_argument('--max-new', type=int, default=1024)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    sft = bool(a.ckpt)
    cond = a.condition or ('sft' if sft else 'baseline')
    if (cond == 'baseline') == sft or a.offset < 0 or a.limit < 0 or a.max_new < 1:
        ap.error('baseline requires no checkpoint, other conditions require a completed checkpoint and valid bounds')
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.licensed:
        R.preflight('eval', out.parent)
        revision = R.revision(a.model_dir)
    scenes, items = R.cases(C.OUT, a.split, cond)
    donor = R.donors(items, scenes if cond == 'different_audio' else None) if cond in ('shuffle', 'different_audio') else {}
    items = items[a.offset:a.offset+a.limit] if a.limit else items[a.offset:]
    if not items:
        raise ValueError('empty Gemma inference chunk')
    if a.device == 'cuda' and not a.licensed:
        M.cap_memory(11.0)
    model, tok, fe, tid = load_backbone(a.model_dir, a.device, a.ple_on_cpu)
    S = SpatialGemma3n(model, lora=sft)
    S.proj.to(a.device)
    if sft:
        with open(a.ckpt, 'rb') as ck:
            if a.checkpoint_sha:
                if hashlib.file_digest(ck, 'sha256').hexdigest() != a.checkpoint_sha:
                    raise ValueError('checkpoint changed')
                ck.seek(0)
            c = torch.load(ck, map_location='cpu', weights_only=False)
        if a.licensed:
            R.check_completed(c, revision)
        elif not c['state']['done']:
            raise ValueError('expected a completed Gemma checkpoint')
        lm = model.model.language_model
        if set(c['lora']) != {k for k, p in lm.named_parameters() if p.requires_grad}:
            raise ValueError('checkpoint adapter keys differ')
        lm.load_state_dict(c['lora'], strict=False)
        S.proj.load_state_dict(c['proj'])
        del c
    model.eval()
    S.proj.eval()
    store = RotationStore(a.split, scenes) if cond in R.rotation.PAIR else M.Store(a.split)
    paired = R.rotation.Inputs(C.OUT, a.split, cond, store) if cond in R.rotation.PAIR else None
    spatial_store = store
    if cond == 'rotate90':
        spatial_store = copy.copy(store)
        spatial_store.E = np.load(C.OUT / f'controls/emb-{a.split}-rot90.npy', mmap_mode='r')
        spatial_store.index = json.loads((C.OUT / f'controls/index-{a.split}-rot90.json').read_text())
    rows = []
    for sid, qi, q in items:
        prompt, _ = encode_example(tok, tid, C.PROMPTS[q['task']]['system'], q['user'], None)
        if not sft:
            i0 = prompt.index(tid['bsa'])
            prompt = prompt[:i0] + prompt[i0 + C.N_SPATIAL + 2:]
        ids = torch.tensor([prompt], device=a.device)
        audio_id = donor[sid, qi] if cond == 'different_audio' else sid
        spatial_id = donor[sid, qi] if cond == 'shuffle' else sid
        mono = store.eval_mono(audio_id)
        if cond == 'different_audio' and np.array_equal(mono, store.eval_mono(sid)):
            raise ValueError(f'identical mono waveform for {sid} and donor {audio_id}')
        f, m = features(fe, mono)
        with torch.no_grad():
            projected = None
            if sft:
                tokens = paired.spatial(sid, qi, mono) if paired else spatial_store.spatial(spatial_id)
                raw = tokens[None].to(a.device)
                projected = S.proj(raw).flatten(0, 1)
                if cond == 'zero':
                    projected.zero_()
                S._spatial = (ids == SPATIAL_PH, projected)
            before = S.hook_calls
            try:
                g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), input_features=f.to(a.device, model.dtype),
                                   input_features_mask=m.to(a.device), max_new_tokens=a.max_new, do_sample=False,
                                   eos_token_id=tid['eot'], pad_token_id=0)
            finally:
                S._spatial = None
            if S.hook_calls - before != int(sft):
                raise RuntimeError('unexpected number of Gemma spatial scatters during generation')
        gen = [t for t in g[0, ids.shape[1]:].tolist() if t != tid['eot']]
        text = tok.decode(gen) if isinstance(tok, ByteTok) else tok.decode(gen, skip_special_tokens=True)
        row = dict(id=sid, qa=qi, task=q['task'], category=q.get('category'), user=q['user'], reference=q['answer'],
                   prediction=text, new_tokens=len(gen))
        if a.condition:
            row.update(condition=cond, audio_id=audio_id, spatial_id=spatial_id if sft else None,
                       mono_sha=hashlib.sha256(mono.tobytes()).hexdigest(),
                       prompt_sha=hashlib.sha256(np.asarray(prompt, dtype='<i8').tobytes()).hexdigest(),
                       projected_sha=hashlib.sha256(projected.float().cpu().numpy().tobytes()).hexdigest() if sft else None)
        rows.append(row)
    R.validate(rows, items, a.max_new)
    R.install(out, ''.join(json.dumps(r) + '\n' for r in rows).encode())
    print(json.dumps(dict(examples=len(rows), out=a.out)))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd in ('train', 'eval'):
        {'train': cmd_train, 'eval': cmd_eval}[cmd](sys.argv[2:])
    else:
        {'verify': cmd_verify, 'count': cmd_count}[cmd]()
