"""Reconstruct prompt hashes from allowed transcripts and audit raw decoded IDs."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from transformers import AutoTokenizer

BASE=Path(__file__).resolve().parents[1]

def records(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifests",type=Path,default=BASE.parent/"manifests/L")
    parser.add_argument("--results",type=Path,default=BASE/"results")
    args=parser.parse_args()
    tok=AutoTokenizer.from_pretrained(BASE/"checkpoint",local_files_only=True)
    cfg=json.loads((BASE/"configs/model.json").read_text())
    eos=json.loads((BASE/"checkpoint/generation_config.json").read_text())["eos_token_id"]
    eos={eos} if isinstance(eos,int) else set(eos)
    roster=defaultdict(lambda:defaultdict(list))
    for row in records(args.manifests/"enrollment.csv"):
        roster[row["meeting_id"]][row["speaker"]].append(row["text"])
    ev=records(args.manifests/"evaluation.csv")
    predictions=records(args.results/"predictions.csv")
    details=[json.loads(l) for l in (args.results/"details.jsonl").read_text().splitlines()]
    checked=0
    for row,p,raw in zip(ev,predictions,details,strict=True):
        assert all(row[k]==p[k]==raw[k] for k in ("meeting_id","utterance_id"))
        if p["inference_status"]=="inference_error":
            assert "error" in raw
            continue
        mid=row["meeting_id"]
        user={"enrollment":dict(sorted(roster[mid].items())),"previous_utterances":json.loads(row["history"]),
              "current_utterance":row["text"]}
        prompt=tok.apply_chat_template([{"role":"system","content":cfg["system"]},
            {"role":"user","content":json.dumps(user,ensure_ascii=False)}],tokenize=False,add_generation_prompt=True)
        assert hashlib.sha256(prompt.encode()).hexdigest()==raw["prompt_sha256"]
        ids=raw["generated_token_ids"]
        assert len(ids)<=cfg["max_new_tokens"]
        body=ids[:-1] if ids and ids[-1] in eos else ids
        response=tok.decode(body,skip_special_tokens=False)
        assert response==raw["response"] and response.strip()==p["predicted_speaker"]
        assert (response.strip() in roster[mid])==(p["inference_status"]=="ok")
        checked+=1
    print(f"Reconstructed {checked}/{len(ev)} actual prompt hashes and decoded raw responses from allowed views.")
if __name__=="__main__":main()
