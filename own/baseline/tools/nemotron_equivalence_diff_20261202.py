"""Nemotron NEM stream (PROTOCOL.md "Registered 2026-12-02 10:10 KST: Nemotron patch equivalence ..."): unified diffs of every function
the 16 GB patch replaces (tools/nemotron_lean_frontend.py) against the official NeMo 9b3fd80 bodies as installed in a stack. CPU only.
    CUDA_VISIBLE_DEVICES= <stack python> -I tools/nemotron_equivalence_diff_20261202.py OUT_DIR
"""
import difflib
import hashlib
import inspect
import json
from pathlib import Path
import sys
import textwrap

sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
import nemotron_lean_frontend as lean  # noqa: E402  (NEMOTRON_LEAN unset: nothing installed)
from nemo.collections.asr.models import SortformerEncLabelModel  # noqa: E402
from nemo.collections.asr.parts.preprocessing.features import FilterbankFeatures  # noqa: E402

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
assert not lean.SPY.get('installed') and SortformerEncLabelModel.test_batch is lean.OFFICIAL_TEST_BATCH


def src(fn):
    return textwrap.dedent(inspect.getsource(fn)).splitlines(keepends=True)


PAIRS = [
    ('SortformerEncLabelModel.test_batch', SortformerEncLabelModel.test_batch, lean.lean_test_batch),
    ('SortformerEncLabelModel.process_signal', SortformerEncLabelModel.process_signal, lean.lean_process_signal),
    ('SortformerEncLabelModel.oom_safe_feature_extraction', SortformerEncLabelModel.oom_safe_feature_extraction, lean.lean_oom_safe_feature_extraction),
    ('FilterbankFeatures.forward', FilterbankFeatures.forward, lean.lean_featurizer_forward),
    ('FilterbankFeatures.stft + torch.functional.stft (centre padding, then ATen stft)', None, lean._lean_stft),
    ('view_as_real(x).pow(2).sum(-1) (inside FilterbankFeatures.forward)', None, lean._lean_power_sum),
]
index = dict(torch=torch.__version__, cuda=torch.version.cuda, official_sha256=lean.OFFICIAL_SHA256,
             patch_sha256=hashlib.sha256(Path(lean.__file__).read_bytes()).hexdigest(), functions=[])
text = []
for name, official, patched in PAIRS:
    a = src(official) if official else src(FilterbankFeatures.stft) + ['\n# torch/functional.py stft:\n'] + src(torch.functional.stft)
    b = src(patched)
    diff = list(difflib.unified_diff(a, b, fromfile=f'official {name}', tofile=f'patch {patched.__name__}', n=2))
    added = sum(1 for l in diff if l.startswith('+') and not l.startswith('+++'))
    removed = sum(1 for l in diff if l.startswith('-') and not l.startswith('---'))
    index['functions'].append(dict(name=name, patched=patched.__name__, lines_added=added, lines_removed=removed))
    text += [f'\n##### {name}\n'] + diff
(out/'patch-vs-official.diff').write_text(''.join(text))
(out/'index.json').write_text(json.dumps(index, indent=1)+'\n')
print(json.dumps(index, indent=1))
