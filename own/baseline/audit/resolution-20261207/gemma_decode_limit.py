"""Replay censored development responses at the paper's greedy decoding budget."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).resolve().parent


@torch.inference_mode()
def evaluate(checkpoint, model, projector, score_dir, groups, val, data, acoustic, tokens, features,
             generate, tokenizer, device, pair):
    digest = hashlib.file_digest
    with checkpoint.open("rb") as src:
        checkpoint_hash = digest(src,"sha256").hexdigest()
    assert checkpoint_hash == "3201f57c6e03f29649654ee042e9cb04dc4ea12807a3de6a7cbe4143d6eb4dc8"
    model.eval()
    projector.eval()
    dest = here / "gemma-decode-1071"
    dest.mkdir(exist_ok=True)
    total, ended, counts = 0, 0, {}
    for dry in (False, True):
        condition = "dry" if dry else "microphone_mean"
        previous = score_dir / ("tasks-dry-1071" if dry else "tasks-1071")
        for task in ("T1","T2","T3","T4"):
            for idx, row in enumerate(groups[task]):
                sid = row["id"]
                path = previous / (task+"-"+sid+".json")
                old = json.loads(path.read_bytes())
                assert old["id"] == sid and old["step"] == 1071
                completed = sum(g["ended"] for g in old["generated"])
                total += 2
                ended += completed
                # One complete early-EOS pair per task/condition controls for the reloaded model.
                if idx != 0 and completed == 2:
                    continue
                receipt = dest / f"{condition}-{task}-{sid}.json"
                if receipt.exists():
                    result = json.loads(receipt.read_bytes())
                    assert result["previous_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
                else:
                    example = val.scenes[sid]["qa"][row["qi"]]
                    with np.load(data.OUT/(sid+".npz")) as item:
                        spatial = [torch.from_numpy(item[k].astype("f4"))[None].to(device) for k in ("native","rotated")]
                        if dry:
                            inputs = acoustic(val,sid)
                        else:
                            f,m = features(item["mono"].astype("f4")*np.float32(10**.5))
                            inputs = f.to(device,model.dtype),m.to(device)
                    prompt,_ = tokens(example,old["reference"][0])
                    with torch.autocast("cuda",dtype=torch.bfloat16):
                        generated = [generate(prompt,sp,inputs,limit=1024,save_ids=True) for sp in spatial]
                    prefix_checks=[]
                    for g,prior,sp in zip(generated,old["generated"],spatial,strict=True):
                        prefix = tokenizer.decode(g["ids"][:160],skip_special_tokens=True)
                        agrees = prefix == prior["text"] and (not prior["ended"] or (g["ended"] and len(g["ids"])<=160))
                        check = {"published_prefix_matches_legacy_text":agrees}
                        if not agrees:
                            with torch.autocast("cuda",dtype=torch.bfloat16):
                                short = generate(prompt,sp,inputs,limit=160,save_ids=True)
                            check["within_limit_replay_matches_legacy"] = (short["text"]==prior["text"] and short["ended"]==prior["ended"])
                            check["matching_prefix_tokens"] = next((i for i,(a,b) in enumerate(zip(short["ids"],g["ids"]))
                                                                    if a!=b), min(len(short["ids"]),len(g["ids"])))
                            check["short_ids"] = short["ids"]
                        prefix_checks.append(check)
                    refs = old["reference"]
                    result = dict(task=task,condition=condition,id=sid,checkpoint=checkpoint_hash,
                        previous_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),short_complete=completed,
                        generated=generated,prefix_checks=prefix_checks,prior_score=old["free_pair"],
                        paper_length_score=pair(task,*[dict(reference=r,prediction=g["text"]) for r,g in zip(refs,generated,strict=True)]))
                    data.seal(receipt,result)
                for g,prior in zip(result["generated"],old["generated"],strict=True):
                    if not prior["ended"]:
                        key = "now_ended" if g["ended"] else "still_censored"
                        counts[key] = counts.get(key,0)+1
    assert total==64 and sum(counts.values()) == total-ended
    data.seal(dest/"complete.json",dict(checkpoint=checkpoint_hash,dev_responses=total,ended_by_160=ended,
        replayed_pairs=len(list(dest.glob("*-T*-*.json"))),limit_1024=counts))
