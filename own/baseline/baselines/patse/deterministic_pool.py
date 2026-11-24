"""Deterministic backward for the native downsampling pools in TIGER's hierarchy."""
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F


class DownsamplePool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, size):
        if size < 1 or size > x.shape[-1]:
            raise ValueError("TIGER pooling expects a positive downsampled length")
        ctx.width, ctx.size = x.shape[-1], size
        return F.adaptive_avg_pool1d(x, size)

    @staticmethod
    def backward(ctx, grad):
        width, size = ctx.width, ctx.size
        if width == size:
            return grad, None
        bins = torch.arange(size, device=grad.device)
        lengths = ((bins + 1) * width + size - 1) // size - bins * width // size
        derivative = grad / lengths.to(grad.dtype)
        sample = torch.arange(width, device=grad.device)
        left = sample * size // width
        right = ((sample + 1) * size - 1) // width
        first = derivative.index_select(-1, left)
        second = derivative.index_select(-1, right)
        return torch.where(left == right, first, first + second), None


def install():
    """Keep the distribution's unmodified pooling forward and avoid backward atomic adds."""
    upstream = sys.modules["patse_tiger_upstream.models.tiger"]
    upstream.F = SimpleNamespace(**{**vars(F), "adaptive_avg_pool1d": lambda x, output_size: DownsamplePool.apply(x, output_size)})
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.use_deterministic_algorithms(True)
