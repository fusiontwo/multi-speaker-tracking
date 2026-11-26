"""Decode speaker summaries or the three Table 4 question groups from original NSF-QA audio."""
import argparse
import fcntl
from functools import lru_cache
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
from txt_norm import get_text_norm

parser = argparse.ArgumentParser()
parser.add_argument('cutset', type=Path)
parser.add_argument('output', type=Path)
parser.add_argument('--device', default='cpu')
parser.add_argument('--pilot', action='store_true')
parser.add_argument('--qa',action='store_true',help='Use the released content, emotion and gender questions in Table 4.')
parser.add_argument('--git-implementation',action='store_true',help='Check the paper repository model class against the packaged checkpoint implementation.')
parser.add_argument('--encoder-batch',type=int,help='maximum number of independent 30 s audio windows per encoder call')
parser.add_argument('--start',type=int,default=0)
parser.add_argument('--count',type=int)
parser.add_argument('--resume',action='store_true')
args = parser.parse_args()
lease_size=int(os.environ.get('DIXTRAL_QA_LEASE_SIZE','0'))
if lease_size<0 or (lease_size and not args.qa):
    parser.error('DIXTRAL_QA_LEASE_SIZE must be positive and used with --qa')

@lru_cache(maxsize=160)
def audio_hash(filename):
    with Path(filename).open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

cuts = CutSet.from_file(args.cutset).to_eager()
assert len(cuts) == 160
args.output.parent.mkdir(parents=True,exist_ok=True)
shard_lock=(args.output.parent/('.'+args.output.name+'.lock')).open('a')
fcntl.flock(shard_lock,fcntl.LOCK_EX)
exists=args.output.exists()
if exists and not (args.output/'command.json').is_file() and not args.resume:
    raise FileExistsError(args.output)
args.output.mkdir(exist_ok=True,parents=True)
command=[sys.executable,*[arg for arg in sys.argv if arg!='--resume']]
if args.qa and args.pilot:
    assert args.start==0 and args.count is None
    (args.output/'pilot-command.json').write_text(json.dumps(command,indent=2)+'\n')
    command.remove('--pilot')
receipt=args.output/'command.json'
if receipt.is_file():
    assert json.loads(receipt.read_text())==command
else:receipt.write_text(json.dumps(command,indent=2)+'\n')
expected = []
for cut in cuts:
    for speaker, questions in cut.custom['speakers'].items():
        if args.qa:
            for q in questions:
                if q['qa_category']=='content' or q['qa_type'] in ('emotion','gender'):
                    expected.append((cut,speaker,[q]))
        else:
            refs = [q for q in questions if q['qa_type']=='summary']
            if refs:
                assert len(refs)==5 and len({q['prompt'] for q in refs})==1
                expected.append((cut, speaker, refs))
if args.qa:
    proof=json.loads((base/'evidence/inputs/dixtral-eval-roster.json').read_text())
    published=proof['public_annotation_counts']
    assert hashlib.sha256(args.cutset.read_bytes()).hexdigest()==proof['cutset_sha256']
    assert len(expected)==2*sum(published[k] for k in ('entity','topic','yes_no','detail','emotion','gender'))
    first={}
    for index,(_,_,refs) in enumerate(expected):
        q=refs[0]
        group='content' if q['qa_category']=='content' else q['qa_type']
        first.setdefault(group,index)
    assert set(first)=={'content','emotion','gender'}
    initial=set(first.values())
    expected=[expected[i] for i in sorted(initial)]+[item for i,item in enumerate(expected) if i not in initial]
else:
    assert len(expected)==758, len(expected)
print('verified',len(expected),'target-speaker prompts',flush=True)
limit=(3 if args.qa else 1) if args.pilot else args.count
planned=expected[args.start:args.start+limit if limit is not None else None]
path=args.output/'predictions.jsonl'
completed=[json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
assert len(completed)<=len(planned)
for row,(cut,speaker,refs) in zip(completed,planned):
    assert (row['cut'],row['speaker'],row['refs'])==(cut.id,speaker,[q['gt_answer'] for q in refs])
    assert row['input_audio_sha256']==audio_hash(cut.recording.sources[0].source)
    assert row['prompt']==refs[0]['prompt'] and isinstance(row['generated'],str)
    if args.qa:
        assert (row['qa_category'],row['qa_type'])==(refs[0]['qa_category'],refs[0]['qa_type'])
if len(completed)==len(planned):
    print('Verified completed shard',len(completed),flush=True)
    raise SystemExit(0)
if exists and not args.resume:
    raise FileExistsError(f'Incomplete shard at {args.output}. Resume with --resume.')
device = torch.device(args.device)
class MergedQA(DixtralDemoProcessor):
    def __init__(self):
        if args.git_implementation:
            from transformers import AutoProcessor
            from models.dixtral.configuration_dixtral import DixtralConfig
            from models.dixtral.modeling_dixtral import DixtralForConditionalGeneration
            weights=root/'models/dixtral'
            config=DixtralConfig.from_pretrained(weights)
            self.model,info=DixtralForConditionalGeneration.from_pretrained(
                weights,config=config,torch_dtype=torch.bfloat16,output_loading_info=True)
            assert not any(info.values()),info
            self.processor=AutoProcessor.from_pretrained(weights,trust_remote_code=True)
            self.model.set_tokenizer(self.processor.tokenizer)
            self.model.config.forced_decoder_ids=None
            self.model.eval()
            proof=dict(git_source_sha256=audio_hash(source/'src/models/dixtral/modeling_dixtral.py'),
                       packaged_source_sha256=audio_hash(weights/'modeling_dixtral.py'),weight_loading=info,
                       config_sha256=audio_hash(weights/'config.json'))
            (args.output/'configuration.json').write_text(json.dumps(proof,indent=2)+'\n')
        else:
            self._load_model()
        self.model.to(device)
processor = MergedQA()
if args.encoder_batch:
    if args.encoder_batch<1:parser.error('--encoder-batch must be positive')
    from transformers.modeling_outputs import BaseModelOutput
    original=processor.model.audio_tower.forward
    def encode_windows(input_features,stno_mask):
        assert len(input_features)==len(stno_mask)
        chunks=[]
        for i in range(0,len(input_features),args.encoder_batch):
            selection=slice(i,i+args.encoder_batch)
            result=original(input_features[selection],stno_mask=stno_mask[selection])
            chunks.append(result.last_hidden_state)
        return BaseModelOutput(last_hidden_state=torch.cat(chunks,dim=0))
    processor.model.audio_tower.forward=encode_windows
dataset = TS_QA_Dataset([cuts], audio_cache_size=1, feature_extractor=processor.processor.feature_extractor,
                        text_norm=get_text_norm('whisper_nsf'), global_lang_id='en')
collator = DataCollatorQA(processor=processor.processor, max_length=1000, model_id='mistralai/Voxtral-Mini-3B-2507',
                          prep_for_generate=True, num_soft_prompts=0)
pending=planned[len(completed):]
for cut,speaker,refs in pending[:lease_size or None]:
    sample = dataset.cut_to_sample(cut, speaker, refs[0])
    del sample['gt_answer']
    batch = collator([sample])
    batch.pop('labels')
    batch = {k: v.to(device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(device) for k,v in batch.items()}
    with torch.inference_mode(), torch.autocast(device.type, dtype=torch.bfloat16):
        ids = processor.model.generate(**batch, max_new_tokens=1000, num_beams=1, do_sample=False)
    answer=processor.processor.tokenizer.decode(ids[0,batch['input_ids'].shape[1]:],skip_special_tokens=True)
    output=dict(cut=cut.id, speaker=speaker, prompt=refs[0]['prompt'], refs=[q['gt_answer'] for q in refs],
                generated=answer,device=str(device),encoder_batch=args.encoder_batch,
                input_audio_sha256=audio_hash(cut.recording.sources[0].source))
    if args.qa:
        output.update(qa_category=refs[0]['qa_category'],qa_type=refs[0]['qa_type'])
    with (args.output/'predictions.jsonl').open('a') as f:
        f.write(json.dumps(output,ensure_ascii=False)+'\n')
    print(cut.id,speaker,flush=True)
