"""Verify five-reference scoring against native predictions and trace repeated prompts in two original batches."""
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import sys

from lhotse import CutSet
import numpy as np
from rouge_score.rouge_scorer import RougeScorer
from transformers import AutoProcessor
import yaml

from dixtral_qa_native import read, summary_answers
from dixtral_qa_native_batch import base, root, roster, sha, source
from dixtral_rouge import verify_item
from verify_dixtral_qa_acoustic_inputs import DataCollatorQA, TS_QA_Dataset, get_text_norm, tensor_receipt


def array_hash(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def trace_batches(rows, sequence, records, cfg, cut):
    repo = root / 'src/dixtral'
    processor = AutoProcessor.from_pretrained(root/'models/dixtral', trust_remote_code=True, local_files_only=True)
    dataset = TS_QA_Dataset([CutSet.from_file(source).to_eager()], feature_extractor=processor.feature_extractor,
                            audio_cache_size=1, text_norm=get_text_norm(cfg['data']['eval_text_norm']),
                            global_lang_id=cfg['data']['global_lang_id'])
    collate = DataCollatorQA(processor=processor, max_length=cfg['training']['generation_max_length'],
                            prep_for_generate=True, num_soft_prompts=cfg['model']['num_soft_prompts'],
                            model_id=cfg['model']['dixtral_base_model'])
    examples = {}
    batch_inputs = {}
    selected = {i for i,_,_ in rows}
    starts = sorted({i-i%4 for i in selected})
    native_hashes, audio_masks = set(), set()
    for start in starts:
        batch = [dataset[i] for i in range(start,start+4)]
        assert all(s['prompt']==q['prompt'] for s,(_,_,q) in zip(batch,sequence[start:start+4],strict=True))
        tensors = collate(batch)
        originals = {k:tensor_receipt(v) for k,v in tensors.items() if hasattr(v,'numpy')}
        batch_inputs[start] = originals
        for offset, sample in enumerate(batch):
            i=start+offset
            if i not in selected:
                continue
            ids=tensors['input_ids'][offset]
            mask=tensors['attention_mask'][offset].bool()
            # Retain the raw audio, conditioning, full padded row and attended text for each native index.
            raw = array_hash(sample['input_features'])
            stno = array_hash(sample['stno_mask'])
            compact = tensor_receipt(ids[mask])
            native_hashes.add(compact['sha256'])
            audio_masks.add((raw, stno))
            examples[i]=dict(batch_start=start, native_row=offset, padded_tokens=len(ids), attended_tokens=int(mask.sum()),
                             attended_tokens_sha256=compact['sha256'],padded_ids_sha256=tensor_receipt(ids)['sha256'],
                             source_sample_sha256=raw,stno_sha256=stno,answer_sha256=hashlib.sha256(records[i].encode()).hexdigest())
        del tensors
        if start == starts[0]:
            # Change a real reference while keeping the original four prompts and raw inputs.
            changed=[dict(s) for s in batch]
            changed[min(selected) % 4]['gt_answer']='Reference substitution for the evaluation control.'
            replacement={k:tensor_receipt(v) for k,v in collate(changed).items() if hasattr(v,'numpy')}
            assert originals.keys()==replacement.keys() and [k for k in originals if originals[k]!=replacement[k]]==['labels']
            reference_control=dict(start=start, before=originals, changed_reference=replacement)
    assert len(native_hashes)==len(audio_masks)==1 and len({records[i] for i in selected})>1
    return dict(rows=examples,batch_inputs=batch_inputs,reference_control=reference_control,source_sha256=sha(repo/'src/data/collators.py'),
                raw_recording_sha256=sha(root / cut['recording']['sources'][0]['source']))


def main():
    evidence = base/'evidence/inputs'
    paired_path = evidence/'dixtral-native-qa-paired-580.json'
    paired = read(paired_path)
    _,cuts,sequence=roster()
    assert paired['differing_questions']==0
    both = []
    cfg_file = None
    for role, name in [('primary','dixtral-native-qa'), ('independent','dixtral-native-qa-independent')]:
        collected = defaultdict(list)
        for group in paired['groups']:
            folder=root/'outputs'/name/group['group']
            receipt=read(folder/'completed.json')
            assert sha(folder/'completed.json')==group[role]['completed_sha256']
            assert receipt['predictions_sha256']==group[role]['predictions_sha256']
            assert receipt['batch_starts']==group[role]['batch_starts']
            for key,row in summary_answers(folder,receipt,sequence):
                collected[key].append(row)
            cfg_file=folder/'hydra/.hydra/config.yaml'
        both.append({k:sorted(v) for k,v in collected.items()})
    assert both[0]==both[1]
    scorer=RougeScorer(['rougeL'],use_stemmer=False)
    complete={k:v for k,v in both[0].items() if len(v)==5}
    details=[]
    changes=[]
    within_batch_pairs=within_batch_differences=0
    for (cut,speaker),values in complete.items():
        answers=[text for _,_,text in values]
        scores=[scorer.score(ref,answers[0])['rougeL'].fmeasure for _,ref,_ in values]
        item=dict(cut=cut,speaker=speaker,indices=[i for i,_,_ in values],answer_hashes=[hashlib.sha256(t.encode()).hexdigest() for t in answers],
                  distinct_answers=len(set(answers)),scores=scores,best=max(scores))
        verify_item(item,values)
        for j,(a,_,t) in enumerate(values):
            for b,_,u in values[j+1:]:
                if a//4==b//4:
                    within_batch_pairs+=1
                    within_batch_differences+=int(t!=u)
        if item['distinct_answers']>1:
            changes.append((values[0][0],cut,speaker))
        details.append(item)
    _, uid, speaker = min(changes)
    pilot=complete[uid,speaker]
    trace=trace_batches(pilot,sequence,{i:t for i,_,t in pilot},yaml.safe_load(cfg_file.read_bytes()),cuts[uid])
    negative = deepcopy(details[0])
    # A coordinated replacement preserves the old best/max and mean consistency assertions.
    negative['scores']=[0.5 if score==0 else 0.0 for score in negative['scores']]
    negative['best']=max(negative['scores'])
    try:
        verify_item(negative,complete[negative['cut'],negative['speaker']])
    except AssertionError:
        rejected=True
    else:
        raise AssertionError('Altered per-reference scores accepted')
    result=dict(paired_evidence_sha256=sha(paired_path),native_questions=paired['questions'],
                summary_rows=sum(map(len,both[0].values())),complete_five_reference_prompts=len(complete),
                different_answers_across_references=len(changes),within_batch_pairs=within_batch_pairs,
                within_batch_different_answers=within_batch_differences,reference_score_comparisons=len(complete)*5,
                altered_score_rejected=rejected,complete_items=details,pilot=dict(cut=uid,speaker=speaker,**trace),
                scope='Fixed paired raw-run prefix; independent LCS check for the first native answer per speaker-device prompt. No full-split ROUGE-L reported. Author repeat selection and tokenization are not established.')
    out=evidence/'dixtral-native-summary-repetitions.json'
    tmp=out.with_suffix('.pending')
    tmp.write_text(json.dumps(result,indent=2)+'\n')
    tmp.replace(out)
    print({k:v for k,v in result.items() if isinstance(v,(int,bool))},uid,speaker,[(k,v['padded_tokens']) for k,v in trace['rows'].items()])


if __name__=='__main__':
    main()
