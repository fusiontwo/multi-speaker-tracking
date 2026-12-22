"""한 레이어의 입력, 출력, 축 의미 및 숫자. --save는 요약 전 원본 텐서를 저장한다."""

import json
from pathlib import Path

import numpy as np


def array(x):
    if hasattr(x, "detach"):
        return x.detach().cpu().numpy()
    return np.asarray(x)


class Trace:
    def __init__(
        self,
        mode="all",
        detail="layers",
        preview=6,
        full=False,
        save=None,
        match="",
        pause=False,
    ):
        self.mode, self.detail, self.n = mode, detail, preview
        self.full, self.root, self.match = full, Path(save) if save else None, match
        self.pause = pause
        self.index = 0
        self.count = 0
        self.active = True

    def begin(self, chunk, active=True):
        self.index, self.active = chunk.index, active
        if active:
            print(f"\n◆ chunk {chunk.index + 1:03d} | {chunk.start:.3f} → {chunk.end:.3f} s")
        if self.root and active:
            self.folder = self.root / f"chunk_{self.index + 1:03d}"
            self.folder.mkdir(parents=True, exist_ok=False)
            self.manifest = self.folder / "index.jsonl"

    def enabled(self, name, op=False):
        if not self.active or self.match not in name:
            return False
        if op and self.detail != "ops":
            return False
        scope = name.partition(".")[0]
        return self.mode == "all" or scope in ("input", self.mode, "shared")

    def say(self, msg):
        if self.active:
            print(msg)

    def values(self, x):
        if not x.size:
            return "∅"
        # 3차원 특징은 최근 time/token의 앞 n개 숫자를 우선 표시
        if not self.full:
            x = x[0, -1] if x.ndim == 3 else x
            x = x.reshape(-1)[: self.n]
        return np.array2string(x, precision=6, threshold=np.inf, max_line_width=118)

    def __call__(self, name, x, y, axes="", op=False):
        if not self.enabled(name, op):
            return y
        a, b = array(x), array(y)
        if not np.isfinite(b).all():
            raise FloatingPointError(f"{name} output contains NaN/Inf")
        self.count += 1
        print(f"  {name} | {axes}")
        print(f"    IN  {a.shape!s:19} {a.dtype!s:10} {self.values(a)}")
        print(f"    OUT {b.shape!s:19} {b.dtype!s:10} {self.values(b)}")
        if self.root:
            event = {
                "chunk": self.index + 1,
                "layer": name,
                "axes": axes,
                "input": list(a.shape),
                "output": list(b.shape),
                "dtype": str(b.dtype),
            }
            dest = self.folder / f"{self.count:05d}_{name}.npz"
            np.savez(dest, x=a, y=b)
            with self.manifest.open("a") as f:
                f.write(json.dumps({**event, "file": dest.name}, ensure_ascii=False) + "\n")
        if self.pause:
            input("Enter ▶ ")
        return y
