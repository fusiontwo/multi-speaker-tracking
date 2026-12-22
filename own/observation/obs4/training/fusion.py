import numpy as np, torch, sys, json, time, copy
from torch.nn import functional as F
from pathlib import Path
from models.recovery import Recovery
from models.attention import Attention
from training.features import train_data
from functools import lru_cache

VARIANTS = [
    "attention",
    "full",
    "efficient",
    "acoustic",
    "posterior",
    "late",
    "concat",
    "no_acoustic",
    "no_intermediate",
    "raw",
    "no_preservation",
    "fixed",
    "no_memory",
    "no_recovery",
    "no_damage",
    "no_phase",
]


def versions():
    return [(v, 13) for v in VARIANTS] + [("full", 42), ("full", 73)]


KEYS = ["g", "s", "p", "y", "valid"]


@lru_cache(None)
def datasets(mode):
    def data(split, typ):
        arr = train_data(split, typ, mode)
        return [torch.from_numpy(arr[k]).float() for k in KEYS]

    tr = [torch.cat(v) for v in zip(*[data("train", typ) for typ in ["synth", "real"]])]
    return tr, [data("dev", typ) for typ in ["synth", "real"]]


def loss(model, b):
    g, s, p, y, valid = b
    logits = model(g, s, p)
    truth = y.transpose(1, 2)
    base = (p >= 0.5).transpose(1, 2)
    penalty = ((base == truth.bool()).all(1) & (truth.sum(1) > 0))[:, None]
    weight = torch.ones_like(truth)
    if model.variant != "no_recovery":
        weight += 1.5 * truth * (~base)
    if model.variant != "no_damage":
        weight += 1.5 * penalty * (1 - truth)
    return (
        F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
        * weight
        * valid[:, None]
    ).mean()


@torch.no_grad()
def utility(model, data):
    # Fixed identity mapping. DER reduction from 1 addition = TP minus increase in max(ref count,hyp count).
    g, s, p, y, v = data
    base = p >= 0.5
    if model is not None:
        q = torch.cat(
            [
                model(*t).transpose(1, 2).sigmoid()
                for t in zip(*(d.split(1024) for d in (g, s, p)))
            ]
        )
    else:
        q = p
    val, j = q.masked_fill(base, -1).max(2)
    tp = y.gather(2, j[..., None]).squeeze(-1)
    exact = (base == y.bool()).all(2)
    delta = tp - (base.sum(2) >= y.sum(2)).float()
    # additional penalty when corrupting an entirely correct frame
    gain = (delta - 0.25 * exact.float()) * v
    grid = (val.clamp(0, 1) * 100).long()
    r = torch.bincount(grid.ravel(), gain.ravel(), minlength=101)
    return (r.flip(0).cumsum(0).flip(0) / y.sum()).numpy()


def tune(model, dev):
    u = np.stack([utility(model, d) for d in dev])
    obj = u.mean(0)
    j = int(obj[1:].argmax() + 1)
    return float(obj[j]), j / 100.0, u[:, j].tolist()


def train(variant, seed):
    name = f"{variant}_{seed}"
    tr, dev = datasets(variant if variant in ("fixed", "raw") else "adaptive")
    torch.manual_seed(seed)
    model = Attention() if variant == "attention" else Recovery(variant)
    model.fit_norm(*tr[:2])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.01)
    history = []
    best = -np.inf
    resume = Path(f"checkpoints/last_{name}.pt")
    if resume.exists():
        pack = torch.load(resume, map_location="cpu", weights_only=False)
        history = pack["history"]
        best = pack["best"]
        model.load_state_dict(pack["model"])
        opt.load_state_dict(pack["opt"])
    for epoch in range(len(history), 18):
        model.train()
        losses = []
        torch.manual_seed(100 * seed + epoch)
        for idx in torch.randperm(len(tr[0])).split(512):
            opt.zero_grad()
            l = loss(model, [v[idx] for v in tr])
            l.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                model.parameters(), 2, error_if_nonfinite=True
            )
            opt.step()
            losses.append(l.item())
        model.eval()
        score, threshold, gains = tune(model, dev)
        history.append(
            dict(
                epoch=epoch,
                loss=float(np.mean(losses)),
                grad=float(grad),
                utility=score,
                t=threshold,
                gains=gains,
            )
        )
        if score > best:
            best = score
            torch.save(
                dict(
                    model=model.state_dict(),
                    sel=history[-1],
                    variant=variant,
                    seed=seed,
                ),
                f"checkpoints/{name}.pt",
            )
        torch.save(
            dict(
                history=history,
                best=best,
                model=model.state_dict(),
                opt=opt.state_dict(),
            ),
            resume,
        )
    Path(f"logs/{name}.json").write_text(json.dumps(history, indent=2))
    print(
        name,
        sum(p.numel() for p in model.parameters()),
        max(history, key=lambda h: h["utility"]),
        time.time() - start,
        flush=True,
    )


if __name__ == "__main__":
    start = time.time()
    control = tune(None, datasets("adaptive")[1])
    Path("configs/posterior_add.json").write_text(json.dumps(control))
    print("control", control, flush=True)
    for v, seed in versions():
        if len(sys.argv) == 1 or v in sys.argv:
            train(v, seed)
