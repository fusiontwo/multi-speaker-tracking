"""Trace real layer calls. Only short samples move to the console."""

from contextlib import contextmanager
import numpy as np


def describe(x):
    if hasattr(x, "detach"):
        shape = tuple(x.shape)
        values = x.detach().reshape(-1)[:3].cpu().numpy()
    else:
        a = np.asarray(x)
        shape, values = a.shape, a.flat[:3]
    return "×".join(map(str, shape)) + " [" + " ".join(f"{v:.3g}" for v in values) + "]"


class Trace:
    def __init__(self, active=False, detail="layers"):
        self.active, self.detail = active, detail
        self.lines = []

    def __call__(self, name, x, y, axes="", op=False):
        if self.active and (not op or self.detail == "ops"):
            self.lines.append(f"  {name:<31} {describe(x):<37} → {describe(y)}")
        return y


@contextmanager
def observe(prefix, layers, trace):
    """Remove hooks even on exceptions. No tensors retained between chunks."""
    handles = []

    def hook(name):
        def show(module, args, kwargs, out):
            x = args[0] if args else next(iter(kwargs.values()))
            y = out[0] if isinstance(out, tuple) else out
            trace(prefix + "." + name, x, y)

        return show

    try:
        if trace.active:
            for name, module in layers:
                handles.append(
                    module.register_forward_hook(hook(name), with_kwargs=True)
                )
        yield
    finally:
        for h in handles:
            h.remove()
