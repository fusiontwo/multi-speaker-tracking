"""Compare acoustic evidence at the last loop-sensitive chunk and its next neighbor."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from accelerate import init_empty_weights
from safetensors import safe_open

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root/'.artifacts/src/dixtral/src'))
from models.dixtral.modeling_dixtral import DixtralConfig, DixtralEncoder, VoxtralMultiModalProjector


def load_encoder():
    weights = root/'.artifacts/models/dixtral'
    config = DixtralConfig.from_pretrained(weights)
    config.audio_config._attn_implementation = 'sdpa'
    with init_empty_weights():
        encoder = DixtralEncoder(config.audio_config)
        projector = VoxtralMultiModalProjector(config)
    mapping = json.loads((weights/'model.safetensors.index.json').read_text())['weight_map']
    for prefix, module in [('audio_tower.',encoder),('multi_modal_projector.',projector)]:
        states = {}
        for shard in set(mapping.values()):
            with safe_open(weights/shard, framework='pt',device='cpu') as stream:
                for key in stream.keys():
                    if key.startswith(prefix):
                        states[key[len(prefix):]] = stream.get_tensor(key)
        module.load_state_dict(states,strict=True,assign=True)
        module.eval()
    return config, encoder, projector


@torch.inference_mode()
def main():
    weights = root/'.artifacts/models/dixtral'
    config, encoder, projector = load_encoder()
    folder = root/'audit/completion-20261203/dixtral/run-mq68ljcc'
    capture = json.loads((folder/'observed-inputs.json').read_text())
    exchange = json.loads((here.parent/'resolution-20261207/dixtral-chunks.json').read_text())['controls']
    def sample(batch, name, slot, k):
        rec = capture['calls'][batch][name]
        path = folder/rec['path']
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest() == rec['file_sha256']
        raw = torch.from_numpy(np.load(path))
        return raw.view(getattr(torch, rec['dtype'].split('.')[-1])).reshape(rec['shape'])[slot*12+k]
    comparisons = {}
    for k in [4,5]:
        features = torch.stack([sample(i,'input_features',i,k) for i in (0,1)])
        mask = torch.stack([sample(i,'stno_mask',i,k) for i in (0,1)])
        assert torch.equal(mask[0],mask[1])
        hidden = encoder(features,stno_mask=mask.to(encoder.dtype)).last_hidden_state
        emb = projector(hidden.reshape(2,-1,config.audio_config.hidden_size*4)).float()
        cosine = torch.nn.functional.cosine_similarity(emb[0],emb[1],dim=-1)
        comparisons[k] = dict(encoder_finite=bool(hidden.isfinite().all()),acoustic_tokens=emb.shape[1],
            projector_rms_by_device=emb.square().mean((1,2)).sqrt().tolist(),
            mean_same_time_cosine=float(cosine.mean()),minimum_same_time_cosine=float(cosine.min()),
            identical_audio_features=bool(torch.equal(features[0],features[1])),
            preserves_native_loop=bool(exchange[f'1_only_{k:02}']['three_plaza_cycles_at']))
    result = dict(checkpoint='83d1ee5649097e4b6c0bd711080aa0cabadd96db', backend='CPU SDPA checkpoint dtype',
        eos=json.loads((weights/'generation_config.json').read_text())['eos_token_id'], comparisons=comparisons)
    (here/'dixtral-encoder.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__ == '__main__':
    main()
