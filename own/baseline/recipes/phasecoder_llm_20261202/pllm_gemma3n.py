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
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pllm_common as C  # noqa: E402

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
    _stub_vision()
    _fix_placeholder_mask()
    from transformers import AutoTokenizer, Gemma3nForConditionalGeneration
    from transformers.models.gemma3n.feature_extraction_gemma3n import Gemma3nAudioFeatureExtractor
    if model_dir == 'tiny':
        torch.manual_seed(0)
        model, tok = Gemma3nForConditionalGeneration(tiny_config()).float(), ByteTok()
        ids = dict(bsa=BSA_ID, esa=ESA_ID, sot=SOT, eot=EOT, bos=BOS)
    else:
        model = Gemma3nForConditionalGeneration.from_pretrained(model_dir, torch_dtype=torch.bfloat16)
        tok = AutoTokenizer.from_pretrained(model_dir)
        conv = tok.convert_tokens_to_ids
        ids = dict(bsa=conv('<unused0>'), esa=conv('<unused1>'), sot=conv('<start_of_turn>'), eot=conv('<end_of_turn>'),
                   bos=tok.bos_token_id)
        assert all(isinstance(v, int) and v != tok.unk_token_id for v in ids.values()), ids
    if ple_on_cpu:
        lm = model.model.language_model
        lm.embed_tokens_per_layer = CPUEmbedding(lm.embed_tokens_per_layer, device)
    model.to(device)
    if ple_on_cpu:
        model.model.language_model.embed_tokens_per_layer.emb.to('cpu')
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


def cmd_train(argv):
    import argparse
    import time
    import pllm_model as M
    import pllm_train as T
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True, help="'tiny' (random, dry run) or the downloaded gemma-3n directory")
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--ple-on-cpu', action='store_true')
    ap.add_argument('--plan', default=str(C.OUT / 'plan.json'))
    ap.add_argument('--max-steps', type=int, default=0, help='stop after N optimizer steps (dry run)')
    ap.add_argument('--max-minutes', type=float, default=55.0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    t_start = time.time()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.device == 'cuda':
        M.cap_memory(11.0)
    model, tok, fe, tid = load_backbone(a.model_dir, a.device, a.ple_on_cpu)
    S = SpatialGemma3n(model, lora=True)
    S.proj.to(a.device)
    lm = model.model.language_model
    lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False}) if a.device == 'cuda' else None
    params = [p for p in model.parameters() if p.requires_grad] + list(S.proj.parameters())
    for p in params:
        p.data = p.data.float()
    opt = torch.optim.AdamW(params, lr=T.LR, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    plan = json.loads(Path(a.plan).read_text())
    store = M.Store('train')
    stages = T.stage_examples(plan, T.pools(store))
    state = dict(stage=0, step_in_stage=0, global_step=0, done=False)
    ck = out / 'resume.pt'
    if ck.exists():
        c = torch.load(ck, map_location='cpu', weights_only=False)
        lm.load_state_dict(c['lora'], strict=False)
        S.proj.load_state_dict(c['proj'])
        opt.load_state_dict(c['opt'])
        state = c['state']
    log = open(out / 'train.jsonl', 'a')
    dev_type = 'cuda' if a.device == 'cuda' else 'cpu'
    while state['stage'] < len(plan['stages']):
        st, exs = plan['stages'][state['stage']], stages[state['stage']]['examples']
        while state['step_in_stage'] < st['steps']:
            if (a.max_steps and state['global_step'] >= a.max_steps) or (time.time() - t_start) / 60 > a.max_minutes:
                torch.save(dict(lora={k: v for k, v in lm.state_dict().items() if 'lora_' in k}, proj=S.proj.state_dict(),
                                opt=opt.state_dict(), state=state), ck)
                return
            k = state['step_in_stage']
            for g in opt.param_groups:
                g['lr'] = T.LR * (1 - k / st['steps'])
            lm.train()
            S.proj.train()
            t0, losses = time.time(), []
            for j in range(T.ACCUM):
                sid, qi = exs[k * T.ACCUM + j]
                q = store.scenes[sid]['qa'][qi]
                prompt, ans = encode_example(tok, tid, C.PROMPTS[q['task']]['system'], q['user'], q['answer'])
                ids = torch.tensor([prompt + ans], device=a.device)
                lab = torch.full_like(ids, -100)
                lab[0, len(prompt):] = torch.tensor(ans, device=a.device)
                f, m = features(fe, store.dry_mono(sid))
                with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=a.device == 'cuda'):
                    o = S.forward(ids, torch.ones_like(ids), f.to(a.device, model.dtype), m.to(a.device),
                                  store.spatial(sid)[None].to(a.device), labels=lab)
                (o.loss / T.ACCUM).backward()
                losses.append(float(o.loss))
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            state['step_in_stage'] += 1
            state['global_step'] += 1
            log.write(json.dumps(dict(step=state['global_step'], stage=state['stage'] + 1, loss=float(np.mean(losses)),
                                      sec=time.time() - t0, peak_gib=torch.cuda.max_memory_allocated() / 2 ** 30
                                      if a.device == 'cuda' else None)) + '\n')
            log.flush()
        state['stage'] += 1
        state['step_in_stage'] = 0
    state['done'] = True
    torch.save(dict(lora={k: v for k, v in lm.state_dict().items() if 'lora_' in k}, proj=S.proj.state_dict(),
                    opt=opt.state_dict(), state=state), ck)


def cmd_eval(argv):
    import argparse
    import pllm_model as M
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--ple-on-cpu', action='store_true')
    ap.add_argument('--ckpt', default='', help='trained resume.pt (omit = untuned Gemma baseline without spatial tokens)')
    ap.add_argument('--split', default='test')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--offset', type=int, default=0, help='chunked evaluation: items[offset:offset+limit]')
    ap.add_argument('--max-new', type=int, default=1024)
    ap.add_argument('--out', required=True)
    a = ap.parse_args(argv)
    if a.device == 'cuda':
        M.cap_memory(11.0)
    model, tok, fe, tid = load_backbone(a.model_dir, a.device, a.ple_on_cpu)
    sft = bool(a.ckpt)
    S = SpatialGemma3n(model, lora=sft)
    S.proj.to(a.device)
    if sft:
        c = torch.load(a.ckpt, map_location='cpu', weights_only=False)
        assert c['state']['done']
        model.model.language_model.load_state_dict(c['lora'], strict=False)
        S.proj.load_state_dict(c['proj'])
    model.eval()
    S.proj.eval()
    store = M.Store(a.split)
    items = [(sid, qi, q) for sid, sc in store.scenes.items() for qi, q in enumerate(sc['qa'])]
    items = items[a.offset:a.offset + a.limit] if a.limit else items[a.offset:]
    rows = []
    for sid, qi, q in items:
        prompt, _ = encode_example(tok, tid, C.PROMPTS[q['task']]['system'], q['user'], None)
        if not sft:                                   # baseline: no spatial block (the model prior to SFT)
            i0 = prompt.index(tid['bsa'])
            prompt = prompt[:i0] + prompt[i0 + C.N_SPATIAL + 2:]
        ids = torch.tensor([prompt], device=a.device)
        f, m = features(fe, store.eval_mono(sid))
        spatial = store.spatial(sid)[None].to(a.device) if sft else None
        with torch.no_grad():                         # greedy, cached generate; the hook scatters on the full-prompt call only
            if spatial is not None:
                S._spatial = (ids == SPATIAL_PH, S.proj(spatial).reshape(-1, S.proj.net[-1].out_features))
            try:
                g = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), input_features=f.to(a.device, model.dtype),
                                   input_features_mask=m.to(a.device), max_new_tokens=a.max_new, do_sample=False,
                                   eos_token_id=tid['eot'], pad_token_id=0)
            finally:
                S._spatial = None
        gen = [t for t in g[0, ids.shape[1]:].tolist() if t != tid['eot']]
        text = tok.decode(gen) if isinstance(tok, ByteTok) else tok.decode(gen, skip_special_tokens=True)
        rows.append(dict(id=sid, qa=qi, task=q['task'], category=q.get('category'), user=q['user'], reference=q['answer'],
                         prediction=text, new_tokens=len(gen)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'w') as f_:
        for r in rows:
            f_.write(json.dumps(r) + '\n')
    print(json.dumps(dict(examples=len(rows), out=a.out)))


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd in ('train', 'eval'):
        {'train': cmd_train, 'eval': cmd_eval}[cmd](sys.argv[2:])
    else:
        {'verify': cmd_verify, 'count': cmd_count}[cmd]()
