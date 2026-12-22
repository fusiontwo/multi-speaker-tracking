"""청크 하나의 레이어 입출력을 모아 인코더별로 순서대로 출력한다."""

import numpy as np


def array(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class Trace:
    def __init__(self, active=True, detail="layers", match="", full=False, save=False):
        self.active = active
        self.detail = detail
        self.match = match
        self.full = full
        self.save = save
        self.lines = []
        self.tensors = {}

    def enabled(self, name, op=False):
        return self.active and self.match in name and (not op or self.detail == "ops")

    def values(self, x):
        if self.full:
            return np.array2string(x, precision=6, threshold=np.inf, max_line_width=118)
        return "[" + " ".join(f"{v:.5g}" for v in x.flat[:6]) + "]"

    def __call__(self, name, x, y, axes="", op=False):
        if not self.enabled(name, op):
            return y
        a, b = array(x), array(y)
        if not np.isfinite(b).all():
            raise FloatingPointError(f"{name} output contains NaN/Inf")
        self.lines.append(
            f"  {name} | {axes}\n"
            f"    IN  {a.shape!s:19} {a.dtype!s:10} {self.values(a)}\n"
            f"    OUT {b.shape!s:19} {b.dtype!s:10} {self.values(b)}"
        )
        if self.save:
            self.tensors[name + ".in"] = a
            self.tensors[name + ".out"] = b
        return y
