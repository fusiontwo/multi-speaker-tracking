"""Imported only inside training / deployment or explicit CPU tensor tests."""

import torch
from torch import nn
from torch.nn import functional as F


def layer(n, width):
    return nn.Sequential(nn.Linear(n, width), nn.LayerNorm(width), nn.GELU())


class MissNet(nn.Module):
    def __init__(self, width=64, hidden=96):
        super().__init__()
        self.acoustic = layer(512 + 8 * 3 + 4 + 3, width)
        self.spatial = layer(16 + 256 + 38, width)
        self.rnn = nn.GRU(2 * width + 6, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden, width), nn.GELU(), nn.Linear(width, 1)
        )

    def forward(self, p, h, aux, s, mask, state=None, prev=None):
        # p [B,L,8 time,8 slots], mask [...,A,S,PC,aux,A age,S age]
        observed = mask[..., 0:1] > 0
        p = torch.where(observed.unsqueeze(-1), p, torch.zeros_like(p))
        h = torch.where(observed, h, torch.zeros_like(h))
        aux = torch.where(mask[..., 3:4] > 0, aux, torch.zeros_like(aux))
        s = torch.cat(
            [
                torch.where(
                    mask[..., 1:2] > 0, s[..., :16], torch.zeros_like(s[..., :16])
                ),
                torch.where(
                    mask[..., 2:3] > 0, s[..., 16:], torch.zeros_like(s[..., 16:])
                ),
            ],
            -1,
        )
        avg = p.mean(2)
        peak = p.amax(2)
        top = avg.topk(2).values
        if prev is None:
            prev = torch.zeros_like(avg[:, :1])
        diff = avg - torch.cat([prev, avg[:, :-1]], 1)
        extra = torch.cat(
            [top, top[..., :1] - top[..., 1:], (avg >= 0.5).float().sum(-1, True)], -1
        )
        z = (
            self.acoustic(
                torch.cat([h, avg, peak, diff, extra, aux * mask[..., 3:4]], -1)
            )
            * mask[..., :1]
        )
        q = self.spatial(
            torch.cat([s[..., :16] * mask[..., 1:2], s[..., 16:] * mask[..., 2:3]], -1)
        ) * mask[..., 1:3].amax(-1, True)
        y, state = self.rnn(torch.cat([z, q, mask], -1), state)
        return self.head(y).squeeze(-1), state, avg[:, -1:]


def miss_loss(logit, target, valid, positive=3.0):
    logit = torch.where(valid > 0, logit, torch.zeros_like(logit))
    target = torch.where(valid > 0, target, torch.zeros_like(target))
    loss = F.binary_cross_entropy_with_logits(
        logit, target, pos_weight=logit.new_tensor(positive), reduction="none"
    )
    return (loss * valid).sum() / valid.sum().clamp_min(1)


class Utility(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.model = nn.Sequential(layer(23, width), nn.Linear(width, 4))

    def forward(self, x):
        o = self.model(x)
        return torch.cat([o[..., :3].sigmoid(), F.softplus(o[..., 3:])], -1)


def action_loss(out, target):
    return F.binary_cross_entropy(out[..., :3], target[..., :3]) + F.smooth_l1_loss(
        out[..., 3:].log1p(), target[..., 3:].log1p()
    )


VARIANTS = ["acoustic", "traditional", "phase", "residual", "no_residual", "full"]


def load_head(root, c, name, device):
    if name not in [*VARIANTS, "utility"]:
        return None
    ck = torch.load(root / f"{name}.pt", map_location="cpu", weights_only=True)
    if (ck["name"], ck["width"], ck["hidden"]) != (name, c.width, c.hidden):
        raise ValueError("checkpoint configuration")
    net = Utility(c.width) if name == "utility" else MissNet(c.width, c.hidden)
    net.load_state_dict(ck["weights"], strict=True)
    return net.eval().to(device)


def estimator(net, device):
    @torch.inference_mode()
    def predict(x):
        return net(torch.as_tensor(x, device=device)).cpu().numpy()

    return predict
