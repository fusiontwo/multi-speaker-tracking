"""Exercise the author's released EMA diffusion prior on the mono author demo mixture."""
from pathlib import Path
import argparse
import sys
import torch
import torchaudio
from omegaconf import OmegaConf

root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
output=parser.parse_args().output
src=root/'src/arraydps'
sys.path.insert(0,str(src))
from src.models.unet_wav import UNet1d
from src.utils.setup import load_ema_weights
cfg=OmegaConf.load(src/'conf/conf_libritts_unet1d_attention_8k.yaml')
net=UNet1d(cfg.unet_wav,torch.device('cpu'))
net=load_ema_weights(net,str(root/'models/arraydps/model_ckpt.pt')).eval()
x,sr=torchaudio.load(str(root/'data/arraydps/example.wav'))
assert sr==8000 and x.shape[0]==1
# The prior accepts a power-of-two crop. This checks one denoiser forward pass.
with torch.inference_mode():
    y=net(x[:,:8192],torch.zeros(1,1))
assert torch.isfinite(y).all()
with output.open('xb') as f:
    torch.save(y,f)
print('input',tuple(x.shape),'prior output',tuple(y.shape))
