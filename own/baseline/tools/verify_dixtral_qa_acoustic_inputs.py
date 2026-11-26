"""Measure repeated audio-tower inputs in the original four-question NSF-QA batches."""
import hashlib
import json
import sys
from pathlib import Path

from lhotse import CutSet
from transformers import AutoProcessor
import yaml

from dixtral_qa_native_batch import base, root, roster, sha, source

repo = root / 'src/dixtral'
sys.path.insert(0, str(repo / 'src'))
from data.collators import DataCollatorQA
from data.local_datasets import TS_QA_Dataset
from txt_norm import get_text_norm


def tensor_receipt(tensor):
    tensor = tensor.contiguous()
    return dict(shape=list(tensor.shape), dtype=str(tensor.dtype),
                sha256=hashlib.sha256(tensor.numpy().tobytes()).hexdigest())


def main():
    proof, by_id, ordered = roster()
    cfg = yaml.safe_load((repo / 'configs/base.yaml').read_text())
    cuts = CutSet.from_file(source).to_eager()
    processor = AutoProcessor.from_pretrained(root/'models/dixtral', trust_remote_code=True, local_files_only=True)
    dataset = TS_QA_Dataset([cuts], feature_extractor=processor.feature_extractor, audio_cache_size=1,
                            text_norm=get_text_norm(cfg['data']['eval_text_norm']), global_lang_id=cfg['data']['global_lang_id'])
    collate = DataCollatorQA(processor=processor, max_length=cfg['training']['generation_max_length'],
                            prep_for_generate=True, num_soft_prompts=cfg['model']['num_soft_prompts'],
                            model_id=cfg['model']['dixtral_base_model'])
    size = proof['batch_size']
    assert size == 4
    signatures = [tuple((cut, speaker) for cut,speaker,_ in ordered[i:i+size]) for i in range(0,len(ordered),size)]
    items, seen = [], {}
    for i in range(0, 32, size):
        samples = [dataset[j] for j in range(i, i+size)]
        assert [s['prompt'] for s in samples] == [q['prompt'] for _,_,q in ordered[i:i+size]]
        batch = collate(samples)
        signature = signatures[i//size]
        fields = {k:tensor_receipt(batch[k]) for k in ('input_features','stno_mask')}
        if signature in seen:
            assert seen[signature] == fields
        seen[signature] = fields
        items.append(dict(start=i, sources=signature, acoustic=fields, input_ids=tensor_receipt(batch['input_ids'])))
    raw = {cut:sha(Path(by_id[cut]['recording']['sources'][0]['source'])) for item in items for cut,_ in item['sources']}
    assert len(seen) > 1 and len(seen) < len(items)
    assert len({r['acoustic']['stno_mask']['sha256'] for r in items}) > 1
    result = dict(cutset_sha256=sha(source), raw_audio_sha256=raw, actual=items,
                  batch_size=size, total_batches=len(signatures), distinct_source_and_mask_layouts=len(set(signatures)),
                  consecutive_identical_layouts=sum(a == b for a,b in zip(signatures, signatures[1:])),
                  scope='Exact collated tensor checks on the first 32 questions. Whole-split counts refer to ordered source and speaker IDs.')
    dest = base / 'evidence/inputs/dixtral-qa-acoustic-inputs.json'
    tmp = dest.with_suffix('.pending')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(dest)
    print(len(items),len(seen),result['total_batches'],result['consecutive_identical_layouts'])


if __name__ == '__main__':
    main()
