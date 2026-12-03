"""Score the blind packet only. No L/S/V output or evaluation label is read here."""
from collections import defaultdict
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sys
from datetime import datetime, timezone

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from transformers import AutoModel, AutoTokenizer
import transformers

HERE = Path(__file__).resolve().parent
BLIND = HERE.parents[1] / "manifests/blind_review.csv"
METHOD = HERE / "method.json"

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def feasible(scores):
    """Bounds are exact because each candidate's two examples can be chosen separately."""
    bounds = {}
    for speaker, similarities in scores.items():
        a, b, c = sorted(similarities)
        bounds[speaker] = ((a+b)/2, (b+c)/2)
    return sorted(s for s, (_, hi) in bounds.items()
                  if all(other == s or hi >= lo for other,(lo,_) in bounds.items()))

def representation_inputs(tok, history, current, limit):
    tokens = tok.encode(current, add_special_tokens=False)
    if not 0 < len(tokens) <= limit-2:
        raise ValueError("The complete current utterance must fit within the encoder limit")
    prefix = []
    for previous in history:
        prefix.extend(tok.encode(previous, add_special_tokens=False))
        prefix.append(tok.sep_token_id)
    budget = limit-len(tokens)-2
    retained = prefix[-budget:] if budget else []
    ids = [tok.cls_token_id,*retained,*tokens,tok.sep_token_id]
    return ids, 1+len(retained), len(tokens), len(prefix)-len(retained)

@torch.inference_mode()
def vectors(name, texts, limit, device):
    directory = HERE/"checkpoint"/name
    tok = AutoTokenizer.from_pretrained(directory,local_files_only=True)
    model = AutoModel.from_pretrained(directory,local_files_only=True).eval().to(device)
    inputs = [representation_inputs(tok,*entry,limit) for entry in texts]
    result = {}
    # Length grouping changes only padding; each sequence has its own attention mask.
    order = sorted(range(len(inputs)),key=lambda i:len(inputs[i][0]))
    for start in range(0,len(order),4):
        batch = order[start:start+4]
        padded = tok.pad({"input_ids":[inputs[i][0] for i in batch]},padding=True,return_tensors="pt")
        states = model(**padded.to(device)).last_hidden_state
        for j,i in enumerate(batch):
            _,offset,size,_ = inputs[i]
            result[texts[i]] = torch.nn.functional.normalize(states[j,offset:offset+size].mean(0),dim=0).cpu().numpy()
    return result, {texts[i]:entry[3] for i,entry in enumerate(inputs)}

def freeze(rows, files):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    dest = HERE/"membership.csv"
    content = stream.getvalue().encode()
    lock = HERE/"receipt.json"
    if lock.exists():
        previous = json.loads(lock.read_text())
        if previous["inputs"] != files or previous["sha256"] != hashlib.sha256(content).hexdigest():
            raise ValueError("Frozen labels or definition differ. Use a new proxy version.")
    if dest.exists() and dest.read_bytes() != content:
        raise ValueError("Existing membership differs")
    if not dest.exists(): dest.write_bytes(content)
    if not lock.exists():
        receipt = dict(sha256=digest(dest), inputs=files, n=len(rows), computed_utc=datetime.now(timezone.utc).isoformat(),
                       python=sys.version,torch=torch.__version__,transformers=transformers.__version__,
                       device=torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu")
        lock.write_text(json.dumps(receipt,indent=2)+"\n")

def main():
    config = json.loads(METHOD.read_text())
    with BLIND.open(newline="") as stream:
        packets = list(csv.DictReader(stream))
    keys = [(r["meeting_id"],r["utterance_id"]) for r in packets]
    if len(set(keys))!=len(keys): raise ValueError("Duplicate evaluation key")
    enrollment = {}
    targets = []
    for r in packets:
        entries = defaultdict(list)
        for s, text in json.loads(r["enrollment"]):
            entries[s].append(text)
        if not all(len(x)==3 for x in entries.values()) or len(entries)<2:
            raise ValueError("Invalid enrollment")
        if enrollment.setdefault(r["meeting_id"],entries)!=entries:
            raise ValueError("Inconsistent enrollment")
        targets.append((tuple(json.loads(r["history"])),r["text"]))
    exemplars = [((),text) for profile in enrollment.values() for items in profile.values() for text in items]
    texts = list(dict.fromkeys(exemplars+targets))
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device=="cuda": torch.cuda.set_per_process_memory_fraction(.053)
    details = [dict(meeting_id=m,utterance_id=u) for m,u in keys]
    files = {"blind_review.csv":digest(BLIND),"method.json":digest(METHOD),"measure.py":digest(Path(__file__))}
    for name, (_,_,expected) in config["encoders"].items():
        model_dir=HERE/"checkpoint"/name
        for path in sorted(model_dir.iterdir()):
            files[f"{name}/{path.name}"]=digest(path)
        if files[f"{name}/model.safetensors"]!=expected: raise ValueError("Incorrect checkpoint")
        embs, dropped = vectors(name,texts,config["token_limit"],device)
        for row,target in zip(details,targets):
            profile = enrollment[row["meeting_id"]]
            scores = {s:[float(embs[target] @ embs[(),ex]) for ex in examples] for s,examples in profile.items()}
            row[name+"_candidates"] = ",".join(feasible(scores))
            row[name+"_full_top"] = max(sorted(scores),key=lambda s:sum(scores[s]))
            row[name+"_cosines"] = json.dumps(scores,sort_keys=True,separators=(",",":"))
            row[name+"_history_tokens_truncated"] = dropped[target]
        print(name, len(details), "scored",flush=True)
    for row in details:
        common = set(row["minilm_candidates"].split(",")) & set(row["mpnet_candidates"].split(","))
        row["shared_candidates"] = ",".join(sorted(common))
        row["linguistic_ambiguity_proxy"] = int(len(common)>=2)
    freeze(details,files)

if __name__=="__main__": main()
