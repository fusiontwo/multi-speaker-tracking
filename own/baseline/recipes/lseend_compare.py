"""Compare the 2025 upload's logits with a fresh AMI test result on one meeting."""
import hashlib
import json
from pathlib import Path
import sys

import hyperpyyaml
import numpy as np
import torch
root=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
src=root/'src/lseend-paper/LS-EEND'
sys.path.insert(0,str(src))
from datasets.diarization_dataset_on_the_fly import KaldiDiarizationDataset
from nnet.model.onl_conformer_retention_enc_1dcnn_tfm_retention_enc_linear_non_autoreg_pos_enc_l2norm_emb_loss_mask import OnlineConformerRetentionDADiarization

folder=root/'outputs/ls-ami-pilot-2'
with (src/'conf/spk_onl_conformer_retention_enc_dec_nonautoreg_ami_infer.yaml').open() as f:
    cfg=hyperpyyaml.load_hyperpyyaml(f)
d=cfg['data']
feat=d['feat']
data=KaldiDiarizationDataset(str(folder),data_type='val',chunk_size=d['val_chunk_size'],
    chunk_step=d['val_chunk_step'],context_size=d['context_recp'],input_transform=d['feat_type'],
    frame_size=feat['win_length'],frame_shift=feat['hop_length'],subsampling=d['subsampling'],
    rate=feat['sample_rate'],label_delay=d['label_delay'],n_speakers=d['num_speakers'],
    use_last_samples=d['use_last_samples'],shuffle=d['shuffle'])
x,_,uri=data[0,cfg['training']['seed']]
net=OnlineConformerRetentionDADiarization(n_speakers=d['num_speakers'],
    in_size=(2*d['context_recp']+1)*feat['n_mels'],**cfg['model']['params']).eval()
raw=torch.load(root/'models/lseend/ami.ckpt',map_location='cpu')
net.load_state_dict({k.removeprefix('model.'):v for k,v in raw.items()},strict=True)
with torch.inference_mode():
    pred,_,_=net.test([x],[len(x)],d['max_speakers']+2)
current=np.load(folder/(uri+'.npy'))
original=pred[0][:,1:-1].numpy()
print(json.dumps({'uri':uri,'max_abs_logit_diff':float(np.abs(original-current).max()),
    'binary_decision_differences':int(np.count_nonzero((original>0)!=(current>0))),
    'feature_sha256':hashlib.sha256(x.numpy().tobytes()).hexdigest(),'shape':list(current.shape)}))
