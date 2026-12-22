from data.scenes import RAW, stack
import torch, numpy as np, sys, time, json
from torch import nn
from torch.nn import functional as F
from pathlib import Path


class Spatial(nn.Module):
    def __init__(self, raw=False):
        super().__init__()
        self.raw = raw
        self.register_buffer("mu", torch.zeros(10))
        self.register_buffer("sd", torch.ones(10))
        self.enc = nn.Sequential(
            nn.Conv1d(10, 24, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(24, 24, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(24, 16, 1),
            nn.SiLU(),
        )
        self.loc = nn.Conv1d(16, 1, 1)
        self.ov = nn.Sequential(nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        x = ((x - self.mu) / self.sd).clamp(-6, 6)
        if self.raw:
            x[:, :, 4:8] = 0
        z = self.enc(x.transpose(1, 2))
        return self.loc(z).squeeze(1), self.ov(
            torch.cat([z.mean(2), z.amax(2)], 1)
        ).squeeze(1)


def data(split):
    items = []
    for f in sorted(RAW.glob(f"maps_{split}_????.npz")):
        with np.load(f) as a:
            x = a["features"]
            y = a["y"].reshape(-1, 24, 24, 2)
            dist = np.abs((np.arange(36) * 10 - a["az"][:, :, None] + 180) % 360 - 180)
            gt = (((y.sum(2) >= 6)[:, :, :, None]) & (dist[:, None] <= 10)).any(2)
            ov = (y.sum(3) == 2).sum(2) >= 6
            items.append((x.reshape(-1, 36, 10), gt.reshape(-1, 36), ov.ravel()))
    return [torch.from_numpy(np.concatenate(v)).float() for v in zip(*items)]


def loss(model, batch):
    x, y, w = batch
    d, q = model(x)
    return (F.softplus(d) - d * y).mul(1 + 6 * y).mean() + (F.softplus(q) - q * w).mul(
        1 + 2 * w
    ).mean() * 0.5


def run(train, dev, raw=False, epochs=16):
    torch.manual_seed(114)
    name = "raw" if raw else "residual"
    model = Spatial(raw).to(device)
    model.mu.copy_(train[0].mean((0, 1)))
    model.sd.copy_(train[0].std((0, 1)).clamp(min=1e-4))
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = np.inf
    start = 0
    resume = Path(f"checkpoints/last_{name}.pt")
    if resume.exists():
        pack = torch.load(resume, weights_only=False, map_location=device)
        model.load_state_dict(pack["model"])
        opt.load_state_dict(pack["opt"])
        best = pack["best"]
        start = pack["epoch"] + 1
    for epoch in range(start, epochs):
        torch.manual_seed(114 + epoch)
        losses = []
        for idx in torch.randperm(len(train[0]), device=device).split(1024):
            opt.zero_grad()
            l = loss(model, [t[idx] for t in train])
            l.backward()
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 3, error_if_nonfinite=True
            )
            opt.step()
            losses.append(l.detach())
        with torch.no_grad():
            val = loss(model, dev).item()
            print(
                name,
                epoch,
                torch.stack(losses).mean().item(),
                val,
                norm.item(),
                time.time() - t0,
                flush=True,
            )
            if val < best:
                torch.save(model.state_dict(), f"checkpoints/{name}.pt")
                best = val
            torch.save(
                dict(
                    model=model.state_dict(),
                    opt=opt.state_dict(),
                    best=best,
                    epoch=epoch,
                ),
                resume,
            )


if __name__ == "__main__":
    t0 = time.time()
    device = sys.argv[1]
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        assert free > 2700 * 2**20
        torch.cuda.set_per_process_memory_fraction(2100 * 2**20 / total)
    train, dev = ([x.to(device) for x in data(s)] for s in ["train", "dev"])
    print(
        "train/dev",
        train[0].shape,
        dev[0].shape,
        "ov",
        train[2].mean().item(),
        flush=True,
    )
    for raw in [False, True]:
        run(train, dev, raw)
