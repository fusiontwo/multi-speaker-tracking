"""Compare the official QA dataset and collator with the summary-run model inputs."""
import hashlib
import json
from pathlib import Path
import sys

from lhotse import CutSet
import torch
from transformers import AutoProcessor, GenerationConfig
import yaml


base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
source = root / 'src/dixtral'
sys.path.insert(0, str(source / 'src'))
from data.collators import DataCollatorQA
from data.local_datasets import TS_QA_Dataset
from txt_norm import get_text_norm

config = yaml.safe_load((source / 'configs/base.yaml').read_text())
qa = yaml.safe_load((source / 'configs/train_qa/dixtral_ft.yaml').read_text())
decode = yaml.safe_load((source / 'configs/decode_qa/qa_ft.yaml').read_text())
assert qa['training']['train_for_qa'] and decode['training']['decode_only']
assert decode['model']['reinit_from'] == 'BUT-FIT/Dixtral_QA'
filename = Path(qa['data']['eval_cutsets'][0].replace('${oc.env:MANIFEST_DIR}', str(root / 'data/manifests')))
cuts = CutSet.from_file(filename).to_eager()
assert len(cuts) == 160
processor = AutoProcessor.from_pretrained(root / 'models/dixtral', trust_remote_code=True)
opts = dict(feature_extractor=processor.feature_extractor, audio_cache_size=1)
official = TS_QA_Dataset([cuts], text_norm=get_text_norm(config['data']['eval_text_norm']),
                         global_lang_id=config['data']['global_lang_id'], **opts)
prior = TS_QA_Dataset([cuts], **opts)
cut = min(cuts, key=lambda item: (item.duration, item.id))
offset = 0
for item in cuts:
    if item.id == cut.id:
        break
    offset += sum(len(q) for q in item.custom['speakers'].values())
questions = [q for group in cut.custom['speakers'].values() for q in group]
local = next(i for i, q in enumerate(questions) if q['qa_type'] == 'summary')
q = questions[local]
sample = official[offset + local]
reference_sample = prior.cut_to_sample(cut, q['speaker'], q)
assert sample['prompt'] == reference_sample['prompt'] == q['prompt']
assert sample['gt_answer'] == reference_sample.pop('gt_answer') == q['gt_answer']
collator_kw = dict(processor=processor, max_length=config['training']['generation_max_length'],
                   prep_for_generate=True, num_soft_prompts=config['model']['num_soft_prompts'])
left = DataCollatorQA(**collator_kw, model_id=config['model']['dixtral_base_model'])([sample])
right = DataCollatorQA(**collator_kw, model_id='Dixtral_QA')([reference_sample])
for inputs in (left, right):
    inputs.pop('labels')
assert left.keys() == right.keys()
fields = {}
for k, value in left.items():
    assert torch.equal(value, right[k]), k
    fields[k] = dict(dtype=str(value.dtype), shape=list(value.shape),
                     sha256=hashlib.sha256(value.contiguous().cpu().numpy().tobytes()).hexdigest())
gc = GenerationConfig.from_pretrained(root / 'models/dixtral')
assert not gc.do_sample and config['training']['generation_num_beams'] == 1
result = dict(cut=cut.id, speaker=q['speaker'], question_index=offset+local,
              sample_selection='shortest evaluation recording; first summary question',
              audio_sha256=hashlib.sha256(Path(cut.recording.sources[0].source).read_bytes()).hexdigest(),
              eval_cutset_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(), model_inputs=fields,
              token_limit=config['training']['generation_max_length'], beams=config['training']['generation_num_beams'],
              do_sample=gc.do_sample, length_penalty=config['decoding']['length_penalty'],
              eval_text_norm=config['data']['eval_text_norm'], language=config['data']['global_lang_id'])
(base / 'evidence/inputs/dixtral-summary-input-parity.json').write_text(json.dumps(result, indent=2) + '\n')
print(result['cut'], list(fields))
