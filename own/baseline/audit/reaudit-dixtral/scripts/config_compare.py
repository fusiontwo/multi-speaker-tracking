"""Compare the model config the README path builds (Voxtral base + DiCoW FDDT config + container overrides, then
reinit_from Dixtral_QA) with the config the scored path builds (Dixtral_QA dir as dixtral_base_model, skip_reinit).
CPU only, no weights read. Mirrors src/models/container.py:76-104 of the official tree (5f5a57f) line by line.
Run: CUDA_VISIBLE_DEVICES= <venv python> -I -B config_compare.py <out.json>
"""
import json
import sys
sys.dont_write_bytecode = True
from pathlib import Path

SRC = Path('/home/yereum/speech-official-XyMSS1/src/dixtral')
sys.path.insert(0, str(SRC/'src'))
sys.path.insert(0, str(SRC))
HUB = Path('/home/yereum/speech-official-XyMSS1/hub-official-dixtral/hub')
VOX = next((HUB/'models--mistralai--Voxtral-Mini-3B-2507/snapshots').iterdir())
DICOW = next((HUB/'models--BUT-FIT--DiCoW_v3_3_large/snapshots').iterdir())
LOCAL = Path('/home/yereum/speech-official-XyMSS1/models/dixtral')

from models.dicow.modeling_dicow import DiCoWConfig  # noqa: E402
from models.dixtral.modeling_dixtral import DixtralConfig  # noqa: E402

# README path (configs/base.yaml model args + decode/w_lora + decode/qa_ft): ctc_weight 0, load fddt from DiCoW
official = DixtralConfig.from_pretrained(str(VOX), num_soft_prompts=0)
dicow = DiCoWConfig.from_pretrained(str(DICOW))
for key, value in dicow.to_dict().items():
    if hasattr(official.audio_config, key):
        setattr(official.audio_config, key, value)
official.audio_config.use_dicow_encoder = True
official.audio_config.ctc_weight = 0.0
official.audio_config.additional_layer = False
official.audio_config.additional_self_attention_layer = False
official.audio_config.pre_ctc_sub_sample = False

local = DixtralConfig.from_pretrained(str(LOCAL), num_soft_prompts=0)


def flat(d, p=''):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(flat(v, p+str(k)+'.'))
        else:
            out[p+str(k)] = v
    return out


a, b = flat(official.to_dict()), flat(local.to_dict())
diff = {k: dict(readme_path=a.get(k, '<absent>'), scored_path=b.get(k, '<absent>')) for k in sorted(set(a) | set(b)) if a.get(k, '<absent>') != b.get(k, '<absent>')}
res = dict(voxtral_snapshot=VOX.name, dicow_snapshot=DICOW.name, n_keys=len(set(a) | set(b)), differences=diff)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1, default=str)+'\n')
for k, v in diff.items():
    print(k, v)
print('n_diff', len(diff))
# weight tying in transformers 4.55 (modeling_utils.py:2998) reads config.get_text_config(decoder=True).tie_word_embeddings
tie = dict(readme_path=official.get_text_config(decoder=True).tie_word_embeddings, scored_path=local.get_text_config(decoder=True).tie_word_embeddings)
res['text_config_tie_word_embeddings_used_by_tie_weights'] = tie
Path(sys.argv[1]).write_text(json.dumps(res, indent=1, default=str)+'\n')
print('tie used by tie_weights', tie)
