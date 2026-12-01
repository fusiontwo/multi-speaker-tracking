"""Are the two RNG streams the SPATEX scene builder uses identical across Python and torch
versions?  Mirrors the call pattern of src/training/dataset.py (LibriSpeechTSEDataset.__getitem__
and _sample_array) on synthetic populations; no data, no files read, CPU only.
Python stream: random.Random(seed) with choice/sample/randint/uniform (Mersenne Twister).
Torch stream: torch.Generator().manual_seed(seed) then torch.rand(n, 3) and torch.randn(n, 3)
(the random-array coordinates and the 1-cm jitter), n = 2..8 (numel 6..24 crosses the
16-element vectorised path of randn).
Usage: rng_versions.py OUT_JSON
"""
import hashlib
import json
import platform
import random
import struct
import sys

import torch

out = sys.argv[1]
MAX = (1 << 63) - 1


def composed(base, epoch, index):
    return (base * 6364136223846793005 + epoch * 1442695040888963407 + index * 22695477) % MAX


seeds = [42 + i for i in range(500)] + [composed(42, 0, i) for i in range(500)]
speakers = [str(i) for i in range(40)]
coords = [(i * 0.05, j * 0.05, 0.0) for i in range(-2, 3) for j in range(-2, 3)]
py = hashlib.sha256()
for s in seeds:
    rng = random.Random(s)
    t = rng.choice(speakers)
    others = rng.sample([x for x in speakers if x != t], 2)
    utt = rng.sample(list(range(57)), 2)
    inter = [rng.choice(list(range(23))) for _ in others]
    crops = [rng.randint(0, m) for m in (17, 40000, 123457, 9)]
    az = [rng.uniform(0, 360) for _ in range(3)]
    n = rng.randint(2, 8)
    geom = rng.choice(['sparse', 'random'])
    a = rng.uniform(0.05, 0.25)
    sel = rng.sample(coords, n)
    big = rng.randrange(MAX)
    py.update(repr((t, others, utt, inter, crops, az, n, geom, a, sel, big)).encode())
th = hashlib.sha256()
for s in seeds:
    for n in range(2, 9):
        g = torch.Generator()
        g.manual_seed(s)
        u = torch.rand(n, 3, generator=g)
        z = torch.randn(n, 3, generator=g)
        th.update(u.numpy().tobytes() + z.numpy().tobytes())
g = torch.Generator()
g.manual_seed(44)
example = dict(rand_8x3_first_row=torch.rand(8, 3, generator=g)[0].tolist())
res = dict(python=sys.version.split()[0], torch=torch.__version__, platform=platform.platform(),
           seeds=len(seeds), python_stream_sha256=py.hexdigest(), torch_stream_sha256=th.hexdigest(),
           torch_default_initial_seed=torch.initial_seed(), example_seed44=example)
open(out, 'w').write(json.dumps(res, indent=1) + '\n')
print(res['python'], res['torch'], res['python_stream_sha256'][:12], res['torch_stream_sha256'][:12],
      res['torch_default_initial_seed'])
