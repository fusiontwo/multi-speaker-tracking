"""Test the fixed-4 auxiliary target and BCE gradient on silence and both visible fixture sets."""
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from torch.nn.functional import binary_cross_entropy_with_logits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TREE = ROOT / ".artifacts/src/spatex"
REL = Path("src/training/network_TACDeFTAN2.py")
sys.path[:0] = [str(ROOT / "tools/spatex_fixed4_compat"), str(TREE)]
from src.training.network_TACDeFTAN2 import Net


def activity(cls, waves, mask):
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.win, model.hop = 256, 128
    frames = model.pad_signal(waves)[0].shape[-1] // model.hop + 1
    return model._compute_oracle_activity(waves, mask, frames)


def gradient(labels):
    logits = torch.zeros_like(labels, requires_grad=True)
    binary_cross_entropy_with_logits(logits, labels).backward()
    return float(logits.grad.mean())


def main():
    torch.set_num_threads(1)
    sets = HERE.parent / "spatex-full-pair-training/inputs"
    with TemporaryDirectory() as stage:
        target = Path(stage) / REL
        target.parent.mkdir(parents=True)
        shutil.copyfile(TREE / REL, target)
        subprocess.run(["patch", "--silent", "-p1", "-i", ROOT / "patches/spatex-silent-activity.patch"], cwd=stage, check=True)
        spec = importlib.util.spec_from_file_location("candidate", target)
        candidate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(candidate)
        records = {}
        for subset in ("gate", "validation"):
            silent = changed = count = frames = 0
            for path in sorted(sets.glob(subset + "-*.pt")):
                scene = torch.load(path, map_location="cpu", weights_only=False)
                waves = scene["images"][:2]
                mask = scene["batch"]["mic_mask"].expand(waves.shape[0], -1)
                a, b = [activity(cls, waves, mask) for cls in (Net, candidate.Net)]
                changed += int((a != b).sum())
                silent += int((waves.abs().amax(dim=(1,2)) == 0).sum())
                count += len(waves)
                frames += a.numel()
            assert count == 32
            records[subset] = dict(targets=count, wholly_silent=silent, changed_frames=changed, frames=frames)
        a, b = [activity(cls, torch.zeros_like(waves[:1]), mask[:1]) for cls in (Net, candidate.Net)]
        assert a.min()==1 and b.max()==0 and gradient(a)<0<gradient(b)
        records["zero_target"] = dict(frames=b.numel(), native_active=int(a.sum()), fixed_active=int(b.sum()),
                                      native_logit_gradient=gradient(a), fixed_logit_gradient=gradient(b))
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
