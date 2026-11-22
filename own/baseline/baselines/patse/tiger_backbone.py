"""Strict original TIGER backbone integration; never labeled trained PATSE."""
from pathlib import Path
import importlib
import json
import sys
import types
from evaluation.io import digest

ROOT=Path(__file__).resolve().parents[2]

def load_backbone(checkpoint_dir,device='cpu'):
    for name,relative in [('patse_tiger_upstream',''),('patse_tiger_upstream.models','models'),('patse_tiger_upstream.layers','layers')]:
        if name not in sys.modules:
            m=types.ModuleType(name);m.__path__=[str(ROOT/'vendor/tiger/look2hear'/relative)];sys.modules[name]=m
    TIGER=importlib.import_module('patse_tiger_upstream.models.tiger').TIGER
    from safetensors.torch import load_file
    p=Path(checkpoint_dir);cfg=json.loads((p/'config.json').read_text())
    model=TIGER(**cfg);weights=load_file(str(p/'model.safetensors'))
    model.load_state_dict(weights,strict=True)
    return model.to(device).eval(),dict(config=cfg,state_tensors=len(weights),
        checkpoint_sha256=digest(p/'model.safetensors'),config_sha256=digest(p/'config.json'),
        status='original_TIGER_backbone_only_not_PATSE')
