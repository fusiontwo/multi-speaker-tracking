"""Isolated optional training dependencies; upstream numerical sources stay unchanged."""
from pathlib import Path
import os
import sys
from typing import TypeVar

ROOT = Path(__file__).resolve().parents[2]


def activate():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    for path in [ROOT / '.runtime/spatialnet_dependencies', ROOT / 'vendor/nbss']:
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    # torch 2.7 removed a typing-only exported name imported by the old sampler.
    import torch.utils.data.distributed as distributed
    if not hasattr(distributed, 'T_co'):
        distributed.T_co = TypeVar('T_co', covariant=True)


activate()
