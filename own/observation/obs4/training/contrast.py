from models.contrast import *
from models.policy import load_policy, decide
from training.counterfactual import build
import json
from pathlib import Path

train, dev = [[build(s, t) for t in ["real", "synth"]] for s in ["train", "dev"]]
x = torch.tensor(np.concatenate([d["obs"] for d in train]))
pay = torch.tensor(np.concatenate([d["utility"].sum(2) for d in train]))
delta = pay[:, :2] - pay[:, 2:]
gate, floor = load_policy("m5_13")
history = {}
for seed in [13, 42, 73]:
    torch.manual_seed(seed)
    model = Contrast()
    m = model.pairs(x)
    model.mu.copy_(m.mean((0, 1)))
    model.sd.copy_(m.std((0, 1)).clamp(min=0.003))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = -np.inf
    hist = []
    for epoch in range(18):
        for idx in torch.randperm(len(x)).split(512):
            d = delta[idx]
            pred = model(x[idx])
            # only differences give positive information about the choice
            loss = ((pred - d).square() * (1 + 6 * (d != 0))).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        gains = []
        for q in dev:
            a = decide(gate, q["obs"], floor=floor)[0]
            b, _ = model.choose(q["obs"], a)
            y = q["utility"].sum(2)
            g = (y[np.arange(len(a)), b] - y[np.arange(len(a)), a % 2 + 2]) * (a >= 0)
            gains.append(float(g.mean()))
        hist.append(dict(epoch=epoch, loss=float(loss.item()), gain_vs_groupB=gains))
        if np.mean(gains) > best:
            best = np.mean(gains)
            torch.save(
                dict(model=model.state_dict(), sel=hist[-1]),
                f"checkpoints/contrast_{seed}.pt",
            )
    history[seed] = hist
    print(seed, best, flush=True)
Path("logs/contrast.json").write_text(json.dumps(history, indent=2))
