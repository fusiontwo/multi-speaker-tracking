"""Fit low-rank Q/V updates on transcript attribution examples from official train meetings."""

import argparse
import random
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from language import CONDITIONS, RESULTS, history_for, profile_for, prompt, rows, run
from manifest import PROPOSAL, seed

CHECKPOINT = PROPOSAL / "llm-only/checkpoint"
ADAPTER = RESULTS / "qwen4b-attribution.pt"


class Adapter(torch.nn.Module):
    def __init__(self, layer, rank=8):
        super().__init__()
        self.base = layer
        self.down = torch.nn.Linear(
            layer.in_features, rank, bias=False, device=layer.weight.device, dtype=torch.float32
        )
        self.up = torch.nn.Linear(
            rank, layer.out_features, bias=False, device=layer.weight.device, dtype=torch.float32
        )
        torch.nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + (self.up(self.down(x.float())) * 2.0).to(x.dtype)


class Tuned:
    def __init__(self):
        torch.manual_seed(421)
        self.tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True)
        self.net = (
            AutoModelForCausalLM.from_pretrained(
                CHECKPOINT, torch_dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
            )
            .to("cuda")
            .eval()
        )
        self.net.requires_grad_(False)
        for block in self.net.model.layers[-4:]:
            for name in ("q_proj", "v_proj"):
                setattr(block.self_attn, name, Adapter(getattr(block.self_attn, name)))
        self.params = {n: p for n, p in self.net.named_parameters() if p.requires_grad}

    def logits(self, p, candidates):
        seq = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": p}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
        ).to("cuda")
        letters = [self.tokenizer.encode(s, add_special_tokens=False) for s in candidates]
        assert all(len(x) == 1 for x in letters)
        return (
            self.net(seq, use_cache=False, logits_to_keep=1).logits[0, -1, [x[0] for x in letters]].float()
        )

    def __call__(self, p, candidates):
        with torch.inference_mode():
            probs = self.logits(p, candidates).softmax(0).tolist()
        return candidates[probs.index(max(probs))], dict(zip(candidates, probs))


def train(model):
    turns = rows("oracle_history")
    enrollment = rows("enrollment")
    labels = {r["uid"]: r["speaker"] for r in rows("scoring_key")}
    examples = []
    for t in rows("targets"):
        if t["role"] != "train":
            continue
        m = t["meeting"]
        en = profile_for(e for e in enrollment if e["meeting"] == m)
        condition = random.Random(seed(t["uid"])).choice(CONDITIONS)
        h = history_for(t, [r for r in turns if r["meeting"] == m], condition)
        examples.append((prompt(t["text"], t["candidates"], en, h), t["candidates"], labels[t["uid"]]))
    random.Random(421).shuffle(examples)
    opt = torch.optim.AdamW(model.params.values(), lr=0.00015)
    for i, (p, ids, y) in enumerate(examples):
        logits = model.logits(p, ids)
        loss = -logits.log_softmax(0)[ids.index(y)]
        (loss / 4).backward()
        if (i + 1) % 4 == 0 or i + 1 == len(examples):
            torch.nn.utils.clip_grad_norm_(list(model.params.values()), 1.0)
            opt.step()
            opt.zero_grad()
    torch.save({n: p.detach().cpu() for n, p in model.params.items()}, ADAPTER)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--secondary", action="store_true")
    args = ap.parse_args()
    model = Tuned()
    if args.train:
        train(model)
    else:
        state = torch.load(ADAPTER, weights_only=True)
        assert set(state) == set(model.params)
        for n, p in model.params.items():
            p.data.copy_(state[n])
    run("tuned4b", model)
    if args.secondary:
        for text, history in [("ref", "predicted"), ("asr", "oracle"), ("asr", "predicted")]:
            run("tuned4b", model, history, text, ("ordered10",))
