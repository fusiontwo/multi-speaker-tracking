"""Generate and score the completed local SFT branch on reconstructed evaluation manifests."""
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

here = Path(__file__).resolve().parent


@torch.inference_mode()
def evaluate(checkpoint, model_dir, model, tok, ids, features, encode, fusion, spatial_id, store_type):
    import pllm_gemma_run as R
    stage=R.C.OUT/"gemma-runs/t1-first-11000-local-eval"
    stage.mkdir(exist_ok=True,parents=True)
    model.eval()
    fusion.proj.eval()
    plan=R.fingerprint("eval",stage,model_dir,checkpoint)
    plan.update(conditions=["sft"],chunk=1,training="local T1-first",inference=R.sha(Path(__file__)))
    run_hash=hashlib.sha256(R.encoded(plan)).hexdigest()
    R.install(stage/"run.json",R.encoded(plan))
    plans={}
    for split in ("test","rsl"):
        scenes,items=R.cases(R.C.OUT,split,"sft")
        plans[split,"sft"]=scenes,items
        store=store_type(split)
        for index,(sid,qi,q) in enumerate(items):
            path=R.chunk_path(stage,split,"sft",index)
            binding=[run_hash,split,"sft",index]
            if path.is_file():
                R.unseal(path,binding,items[index:index+1])
                continue
            mono=store.eval_mono(sid)
            f,mask=features(mono)
            prompt,_=encode(tok,ids,R.C.PROMPTS[q["task"]]["system"],q["user"],None)
            tokens=torch.tensor([prompt],device="cuda")
            with torch.autocast("cuda",dtype=torch.bfloat16):
                projected=fusion.proj(store.spatial(sid)[None].to("cuda")).flatten(0,1)
                before=fusion.hook_calls
                fusion._spatial=(tokens==spatial_id,projected)
                try:
                    output=model.generate(input_ids=tokens,attention_mask=torch.ones_like(tokens),input_features=f.to("cuda",model.dtype),
                        input_features_mask=mask.to("cuda"),max_new_tokens=R.MAX_NEW,do_sample=False,eos_token_id=ids["eot"],pad_token_id=0)
                finally:
                    fusion._spatial=None
            assert fusion.hook_calls==before+1
            generated=output[0,len(prompt):].tolist()
            if generated[-1]==ids["eot"]:
                generated.pop()
            row=dict(id=sid,qa=qi,task=q["task"],category=q.get("category"),user=q["user"],reference=q["answer"],
                prediction=tok.decode(generated,skip_special_tokens=True),new_tokens=len(generated),condition="sft",
                audio_id=sid,spatial_id=sid,mono_sha=hashlib.sha256(mono.tobytes()).hexdigest(),
                projected_sha=hashlib.sha256(projected.float().cpu().numpy().tobytes()).hexdigest(),
                prompt_sha=hashlib.sha256(np.asarray(prompt,dtype="<i8").tobytes()).hexdigest())
            R.seal(path,binding,[row],items[index:index+1])
    R.publish(stage,plans,run_hash,chunk_size=1)
    cells = metric_cells(stage)
    R.install(here/"gemma-local-final.json",R.encoded(dict(run=run_hash,publication=R.sha(stage/"results/publication.json"),
              official_cells=0,local_cells=cells)))


def metric_cells(stage):
    import pllm_gemma_run as R
    keys={"azimuth MAE":("primary","mae_az_deg"),"elevation MAE":("primary","mae_el_deg"),"distance MAE":("primary","mae_dist_m"),
          "accuracy":("accuracy_pct",),"mean WER":("wer","wer_mean_pct"),"median WER":("wer","wer_median_pct")}
    cells=[]
    for ref in csv.DictReader((here.parents[1]/"FINAL_GEMMA_METRICS.csv").open()):
        split={"Synthetic":"test","RSL2019":"rsl"}[ref["dataset"]]
        score_path=stage/"results/sft/eval"/f"score-A-{split}.json"
        companion=score_path.with_name(f"score-AB-{split}.json")
        comparison=json.loads(companion.read_bytes())["sft"]
        assert comparison["compared"]>0 and not comparison["over_1e9"]
        second=score_path.with_name(f"score-B-{split}.json")
        values=[]
        for p in (score_path,second):
            value=json.loads(p.read_bytes())["sft"][ref["task"]]
            for key in keys[ref["metric"]]:
                value=value[key]
            if value is not None and (type(value) not in (float,int) or not math.isfinite(value)):
                raise ValueError(f"Invalid {ref['task']} {ref['metric']} in {p}")
            values.append(value)
        a,b=values
        if (a is None)!=(b is None) or (a is not None and abs(a-b)>1e-9):
            raise ValueError(f"Scorers disagree on {split} {ref['task']} {ref['metric']}: {values}")
        cells.append(dict(dataset=ref["dataset"],task=ref["task"],metric=ref["metric"],paper=ref["paper_value"],local=a,
                          status="MEASURED" if a is not None else "UNDEFINED",
                          score_a_sha256=R.sha(score_path),score_b_sha256=R.sha(second),comparison_sha256=R.sha(companion),
                          scorer_scripts={k:R.sha(R.HERE/k) for k in ("pllm_score.py","pllm_score_independent.py")}))
    assert len(cells)==24
    return cells
