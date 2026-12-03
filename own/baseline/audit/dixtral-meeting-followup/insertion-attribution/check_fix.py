"""Regression tests run against the unmodified pinned release and patched copy."""
from pathlib import Path
from runpy import run_path
from txt_norm import get_text_norm
base=Path(__file__).resolve().parent
fn=lambda p:run_path(str(base/p))['truncate_at_repeating_ngram']
old=fn('source/src/data/postprocess.py')
new=fn('corrected/src/data/postprocess.py')
norm=get_text_norm('whisper_nsf')
for prefix in ['','please listen','a real hallucination']:
    text=(prefix+' '+'one two three '*10).strip()
    assert old(text).split()[-1]=='_HALUCINATION_'
    assert norm(old(text)).split()==norm(prefix).split()+['halucination']
    assert new(text)==prefix
for text in ['a real hallucination','genuinely spoken halucination','hello '*9, 'one two three '*9]:
    assert old(text)==new(text)==text
print('Passed marker production, normalization, empty prefix, preserved lexical text and subthreshold controls.')
# Exercise the scorer entry point with one real generated row and a deliberately
# injected lexical loop. The mutation tests the bug independently of the model.
import json
import numpy as np
from unittest.mock import patch
from lhotse import CutSet
from transformers import AutoProcessor
from utils import evaluation
row=json.loads((base/'ami-raw.jsonl').read_text().splitlines()[0])
cut,=CutSet.from_file(base/'ami.jsonl.gz')
tok=AutoProcessor.from_pretrained(base.parents[2]/'.artifacts/models/dixtral',local_files_only=True).tokenizer
suffix=tok.encode(' cycle word phrase'*12,add_special_tokens=False)
trace=row['prompt_ids']+row['new_ids'][:-1]+suffix+[tok.eos_token_id]
def extract(ids,handler):
    with patch.object(evaluation,'truncate_at_repeating_ngram',handler):
        seg,=evaluation.process_session(np.array(ids),tok,row['speaker'],cut)
        return seg['text']
original=extract(row['all_token_ids'],old)
assert original==row['release']==extract(row['all_token_ids'],new)
before,after=extract(trace,old),extract(trace,new)
assert norm(before).split()==norm(after).split()+['halucination']
assert norm(after)==norm(original)
(base/'fix-test.json').write_text(json.dumps(dict(cut=cut.id,speaker=row['speaker'],original=original,
        scored_before=norm(before),scored_after=norm(after),injected_suffix='cycle word phrase',copies=12,
        native_unmodified_row_equal=True,synthetic_regressions_pass=True),indent=2)+'\n')
