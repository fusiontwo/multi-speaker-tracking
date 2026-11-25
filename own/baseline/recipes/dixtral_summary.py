"""Decode one fresh summary per (raw recording, speaker, prompt) in NSF-QA eval."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch
from lhotse import CutSet

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
source = root / 'src/dixtral'
sys.path[:0] = [str(source / 'src'), str(source), str(source / 'demo')]
os.environ['DIXTRAL_MODEL'] = str(root / 'models/dixtral')
from pipeline import DixtralDemoProcessor
from data.local_datasets import TS_QA_Dataset
from data.collators import DataCollatorQA

parser = argparse.ArgumentParser()
parser.add_argument('cutset', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--device', default='cpu')
parser.add_argument('--pilot', action='store_true')
args = parser.parse_args()
cuts = CutSet.from_file(args.cutset).to_eager()
assert len(cuts) == 160
device = torch.device(args.device)
class MergedQA(DixtralDemoProcessor):
    def __init__(self):
        self._load_model()
        self.model.to(device)
processor = MergedQA()
dataset = TS_QA_Dataset([cuts], audio_cache_size=1, feature_extractor=processor.processor.feature_extractor)
collator = DataCollatorQA(processor=processor.processor, max_length=1000, model_id='Dixtral_QA',
                          prep_for_generate=True, num_soft_prompts=0)
args.output.mkdir(exist_ok=False, parents=True)
expected = []
for cut in cuts:
    for speaker, questions in cut.custom['speakers'].items():
        refs = [q for q in questions if q['qa_type']=='summary']
        if refs:
            assert len(refs)==5 and len({q['prompt'] for q in refs})==1
            expected.append((cut, speaker, refs))
assert len(expected)==758, len(expected)
print('verified',len(expected),'recording/speaker pairs',flush=True)
for cut, speaker, refs in (expected[:1] if args.pilot else expected):
    sample = dataset.cut_to_sample(cut, speaker, refs[0])
    del sample['gt_answer']
    batch = collator([sample])
    batch.pop('labels')
    batch = {k: v.to(device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(device) for k,v in batch.items()}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        ids = processor.model.generate(**batch, max_new_tokens=1000, num_beams=1, do_sample=False)
    answer=processor.processor.tokenizer.decode(ids[0,batch['input_ids'].shape[1]:],skip_special_tokens=True)
    output=dict(cut=cut.id, speaker=speaker, prompt=refs[0]['prompt'], refs=[q['gt_answer'] for q in refs],
                generated=answer, input_audio_sha256=hashlib.sha256(Path(cut.recording.sources[0].source).read_bytes()).hexdigest())
    with (args.output/'predictions.jsonl').open('a') as f:
        f.write(json.dumps(output,ensure_ascii=False)+'\n')
    print(cut.id,speaker,flush=True)
