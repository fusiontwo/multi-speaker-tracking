"""Verify every tensor selected by ArrayDPS's public EMA loader against the checkpoint."""
import hashlib
import json
from pathlib import Path
import sys

from omegaconf import OmegaConf
import torch

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / '.artifacts').resolve()
SRC = ROOT / 'src/arraydps'
sys.path.insert(0,str(SRC))
from src.models.unet_wav import UNet1d
from src.utils.setup import load_ema_weights


def main():
    checkpoint = ROOT / 'models/arraydps/model_ckpt.pt'
    expected = json.loads((BASE/'locks/direct.json').read_text())['arraydps/model_ckpt.pt']['sha256']
    with checkpoint.open('rb') as stream:
        assert hashlib.file_digest(stream,'sha256').hexdigest()==expected
    cfg = OmegaConf.load(SRC/'conf/conf_libritts_unet1d_attention_8k.yaml')
    net = load_ema_weights(UNet1d(cfg.unet_wav, torch.device('cpu')), str(checkpoint)).eval()
    released = torch.load(checkpoint,map_location='cpu',weights_only=False,mmap=True)
    actual = net.state_dict()
    assert list(actual)==list(released['model'])==list(dict(net.named_parameters()))
    assert len(actual)==len(released['ema_weights'])
    tensors = []
    for (name,value),ema in zip(actual.items(),released['ema_weights']):
        assert value.dtype==ema.dtype and value.shape==ema.shape and torch.equal(value,ema)
        tensors.append(dict(name=name, shape=list(value.shape), dtype=str(value.dtype),
                       sha256=hashlib.sha256(memoryview(value.numpy()).cast('B')).hexdigest(),
                       differs_from_training_tensor=not torch.equal(value,released['model'][name])))
    result=dict(checkpoint_sha256=expected, checkpoint_step=int(released['step']), tensors=tensors, matched=len(tensors),
                differs_from_training_state=sum(r['differs_from_training_tensor'] for r in tensors),
                total_parameters=sum(p.numel() for p in net.parameters()))
    (BASE/'evidence/inputs/arraydps-ema-tensors.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['checkpoint_step'],result['matched'],result['differs_from_training_state'],result['total_parameters'])


if __name__=='__main__':
    main()
