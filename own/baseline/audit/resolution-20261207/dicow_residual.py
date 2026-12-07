"""Identify the first observed difference for the last remaining Plaza word."""
from pathlib import Path
import json

here=Path(__file__).resolve().parent
parent=here/"dicow-residual"/"cross_and_linear"
def read(path):
    return json.loads(path.read_bytes())

target=read(here.parent/"final-20261206/dicow/comparison.json")
original=target["raw_tokens"]["single"]
pair=read(here/"dicow-full/cross_and_linear/pair/full-tokens.json")
eos=pair["tokenizer_eos"]
original=original[:next((i+1 for i,t in enumerate(original) if t in eos),len(original))]
single_result,pair_result=[read(parent/view/"full-tokens.json") for view in ("single","pair")]
assert single_result["tokens"][0]==original and pair_result["tokens"]==pair["tokens"]
a,b=[read(parent/view/"forced-window.json") for view in ("single","pair")]
assert a["seek"]==b["seek"] and a["prompt"]==b["prompt"] and len(a["steps"])==len(b["steps"])==1
beams={tuple(row["prefix"]):row for row in a["word_beams"]}
matched=[dict(single=beams[tuple(r["prefix"])],pair=r) for r in b["word_beams"] if tuple(r["prefix"]) in beams]
assert matched, "No word was observed after the same real beam prefix"
result=dict(recording=target["target"],seek=a["seek"],word_ids=[1237,884],
    single_attention_frames=a["attention_frames"],pair_attention_frames=b["attention_frames"],
    same_features=a["features_sha256"]==b["features_sha256"],
    same_stno_mask=a["stno_mask_sha256"]==b["stno_mask_sha256"],
    same_encoder=a["steps"][0]["encoder_sha256"]==b["steps"][0]["encoder_sha256"],
    same_output_tokens=a["selected_tokens"]==b["selected_tokens"],paired_word_beams=matched)
path=parent.parent/"comparison.json"
pending=path.with_suffix(".pending")
pending.write_text(json.dumps(result,indent=1)+"\n")
pending.replace(path)
