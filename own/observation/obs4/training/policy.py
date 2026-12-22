"""Recovery prediction without unobserved fine-channel inputs; difference supervision stratified by speaker rank."""

from models.policy import Policy, decide
from training.counterfactual import build
import torch, time, json, numpy as np
from pathlib import Path
from torch.nn.functional import binary_cross_entropy_with_logits as bce


def measure(m, d):
    a, u, _, _ = decide(m, d["obs"])
    true = d["utility"].sum(2)
    val = true[np.arange(len(true)), a]
    return np.array(
        [np.where(u.max(1) - 0.001 > f, val, 0).mean() for f in floors]
    ), val.mean()


def fit(tr, dev, contrast, seed):
    name = ("m6" if contrast else "m5") + f"_{seed}"
    torch.manual_seed(seed)
    model = Policy(contrast)
    x, r, y, c = [torch.tensor(tr[k]) for k in ["obs", "risk", "rates", "utility"]]
    model.mu.copy_(x.mean(0))
    model.sd.copy_(x.std(0).clamp(min=0.003))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = -np.inf
    history = []
    for epoch in range(22):
        model.train()
        losses = []
        for j in torch.randperm(len(x)).split(512):
            risk, rates, delta = model(x[j])
            target = c[j] - c[j].mean(1, keepdim=True)
            loss = bce(risk, r[j]) + 0.7 * bce(rates, y[j])
            if contrast:
                # emphasize true intervention disagreements, train on sign and magnitude by speaker rank
                loss = (
                    loss
                    + 6 * ((delta - target).square() * (1 + 8 * target.abs())).mean()
                )
            opt.zero_grad()
            loss.backward()
            g = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2, error_if_nonfinite=True
            )
            opt.step()
            losses.append(loss.item())
        model.eval()
        grid, fixed = zip(*(measure(model, d) for d in dev))
        score = np.mean(grid, 0)
        i = int(score.argmax())
        # one common validation rule balancing always-on treatment and abstention
        val = float(score[i] + np.mean(fixed))
        history.append(
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                grad=float(g),
                utility=val,
                floor=floors[i],
                fixed=float(np.mean(fixed)),
            )
        )
        if val > best:
            best = val
            torch.save(
                dict(model=model.state_dict(), contrast=contrast, sel=history[-1]),
                "checkpoints/" + name + ".pt",
            )
    Path("logs/" + name + ".json").write_text(json.dumps(history, indent=2))
    print(name, max(history, key=lambda h: h["utility"]), flush=True)


if __name__ == "__main__":
    floors = [-0.05, -0.02, -0.01, 0.0, 0.002, 0.005, 0.01, 0.02, 0.03]
    train, dev = [[build(s, t) for t in ("synth", "real")] for s in ("train", "dev")]
    train = {k: np.concatenate([d[k] for d in train]) for k in train[0]}
    fixed = np.mean([d["utility"].sum(2).mean(0) for d in dev], 0)
    print("dev fixed", fixed)
    Path("configs/best_action.json").write_text(
        json.dumps(dict(utility=fixed.tolist(), best=int(fixed.argmax())))
    )
    for seed in (13, 42, 73):
        for contrast in [False, True]:
            fit(train, dev, contrast, seed)
