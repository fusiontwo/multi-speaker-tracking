"""M3. Slot queries attend to acoustic, spatial and posterior tokens."""

from models.recovery import Recovery
import torch
from torch import nn


class Attention(Recovery):
    def __init__(self):
        super().__init__("concat")
        del self.context, self.slot, self.fuse
        self.ac = nn.Linear(192, 40)
        self.pc = nn.Linear(256, 40)
        self.post = nn.Linear(44, 40)
        self.query = nn.Linear(19, 40)
        self.att = nn.MultiheadAttention(40, 4, batch_first=True, dropout=0.12)
        self.out = nn.Sequential(nn.Linear(80, 24), nn.SiLU(), nn.Linear(24, 3))

    def forward(self, g, s, p):
        x = ((g - self.gmean) / self.gstd).clamp(-4, 4)
        u = ((s - self.smean) / self.sstd).clamp(-4, 4)
        u = u.clone()
        u[:, :, 14:18] = 0
        k = torch.stack(
            [
                self.ac(x[:, 6:198]),
                self.pc(x[:, 236:492]),
                self.post(torch.cat([x[:, :6], x[:, 198:236]], 1)),
            ],
            1,
        )
        q = self.query(u)
        z = self.out(torch.cat([q, self.att(q, k, k, need_weights=False)[0]], 2))
        return (
            z[:, :, 0, None]
            + (z[:, :, 1, None].sigmoid() + 0.06)
            * torch.logit(p.transpose(1, 2), eps=1e-6)
            + z[:, :, 2, None] * torch.linspace(-1, 1, 24, device=p.device)
        )
