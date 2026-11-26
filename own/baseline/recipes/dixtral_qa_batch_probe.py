"""Compare the released four-question QA collator with per-question inputs on the same original audio."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

from lhotse import CutSet
import torch
from transformers import AutoProcessor
import yaml

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
source = root/'src/dixtral'
sys.path.insert(0, str(source/'src'))
from data.collators import DataCollatorQA
from data.local_datasets import TS_QA_Dataset
from txt_norm import get_text_norm


def digest(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


config = yaml.safe_load((source/'configs/base.yaml').read_text())
qa = yaml.safe_load((source/'configs/train_qa/dixtral_ft.yaml').read_text())
size = qa['training']['per_device_eval_batch_size']
assert size == 4
cutset = Path(qa['data']['eval_cutsets'][0].replace('${oc.env:MANIFEST_DIR}', str(root/'data/manifests')))
cuts = CutSet.from_file(cutset).to_eager()
processor = AutoProcessor.from_pretrained(root/'models/dixtral', trust_remote_code=True)
dataset = TS_QA_Dataset([cuts], feature_extractor=processor.feature_extractor, audio_cache_size=1,
                        text_norm=get_text_norm(config['data']['eval_text_norm']), global_lang_id=config['data']['global_lang_id'])
collator = DataCollatorQA(processor=processor, max_length=config['training']['generation_max_length'],
                         prep_for_generate=True, num_soft_prompts=config['model']['num_soft_prompts'],
                         model_id=config['model']['dixtral_base_model'])
ordered = [(c.id, q) for c in cuts for qs in c.custom['speakers'].values() for q in qs]
cut = min(cuts, key=lambda c:(c.duration, c.id))
start = next(i for i in range(0, len(ordered)-size+1, size)
             if all(uid == cut.id for uid, _ in ordered[i:i+size])
             and any(q['qa_type'] == 'summary' for _, q in ordered[i:i+size]))
samples = [dataset[i] for i in range(start, start+size)]
questions = [q for _,q in ordered[start:start+size]]
assert all(s['prompt'] == q['prompt'] and s['gt_answer'] == q['gt_answer'] for s,q in zip(samples, questions))
batch = collator(samples)
rows = []
cursor = 0
for j,(sample,q) in enumerate(zip(samples,questions)):
    one = collator([sample])
    length = int(one['attention_mask'].sum())
    batched_mask = batch['attention_mask'][j].bool()
    positions = torch.where(batched_mask)[0]
    alone = one['input_ids'][0,one['attention_mask'][0].bool()]
    assert torch.equal(batch['input_ids'][j,batched_mask],alone) and len(positions)==length
    fields = {}
    n = len(one['input_features'])
    for field in ('input_features','stno_mask'):
        part = batch[field][cursor:cursor+n]
        assert torch.equal(part,one[field]), (j,field,part.shape,one[field].shape)
        fields[field] = dict(shape=list(part.shape),sha256=digest(part))
    cursor += n
    rows.append(dict(index=start+j, speaker=q['speaker'], qa_type=q['qa_type'], prompt=q['prompt'],
                     input_tokens=length, input_ids_sha256=digest(alone),
                     left_pad=int(positions[0]), right_pad=len(batched_mask)-1-int(positions[-1]),
                     acoustic_fields=fields))
assert cursor == len(batch['input_features']) == len(batch['stno_mask'])
filename = Path(cut.recording.sources[0].source)
summary = dict(recording=cut.id, raw_audio_sha256=hashlib.sha256(filename.read_bytes()).hexdigest(),
               cutset_sha256=hashlib.sha256(cutset.read_bytes()).hexdigest(), batch_size=size,
               first_index=start, rows=rows, number_of_distinct_prompts=len(Counter(s['prompt'] for s in samples)),
               batch_shape=list(batch['input_ids'].shape), batch_input_ids_sha256=digest(batch['input_ids']),
               batch_attention_mask_sha256=digest(batch['attention_mask']))
out = base/'evidence/inputs/dixtral-batch-padding.json'
out.write_text(json.dumps(summary,indent=2)+'\n')
print(cut.id, [(r['qa_type'],r['input_tokens'],r['left_pad'],r['right_pad']) for r in rows])
