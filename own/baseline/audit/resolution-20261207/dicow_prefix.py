"""Observe the native long-form beam states at the registered first differing timestamp."""
import copy
import hashlib
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

here=Path(__file__).resolve().parent
root=here.parents[1]
target=json.loads((here.parent/"final-20261206/dicow/comparison.json").read_text())
receipt=json.loads((here.parent/"completion-20261203/dicow/recovery/verified/nsf-diar-b.json").read_text())
idx=target["raw_tokens"]["first_different_token"]
prefix=target["raw_tokens"]["single"][:idx]
choices=[target["raw_tokens"][k][idx] for k in ("single","pair")]
views={"single":1,"pair":2,"padded_single":2}

def observe(view):
    import torch
    from data import local_datasets
    from transformers.generation.logits_process import LogitsProcessorList
    from utils.trainers import CustomTrainer
    school=local_datasets.LhotseLongFormDataset
    class Cuts(school):
        def __len__(self):
            return views[view]
        def __getitem__(self,index):
            if index<0 or index>=len(self):raise IndexError(index)
            full=copy.copy(self)
            full.__class__=school
            assert len(full)==777
            item=full[776 if index==0 else 0]
            assert item["transcript"]==",".join([target["target"],target["partner"]][index])
            return item
    local_datasets.LhotseLongFormDataset=Cuts

    step=CustomTrainer.prediction_step
    def capture(trainer,model,inputs,*a,**kw):
        if view=="padded_single":
            # Apply the original collator to the real pair, then decode its target row alone.
            for k,v in list(inputs.items()):
                if hasattr(v,"shape") and v.ndim and v.shape[0]==2 or isinstance(v,(list,tuple)) and len(v)==2:
                    inputs[k]=v[:1]
        original=model._fix_timestamps_from_segmentation
        def record_segments(output):
            records=[]
            for seg in output["segments"][0]:
                records.append(dict(start=float(seg["start"]),end=float(seg["end"]),
                                    tokens=seg["tokens"].tolist()))
            Path("native-segments.json").write_text(json.dumps(records))
            return original(output)
        model._fix_timestamps_from_segmentation=record_segments
        loss,tokens,labels=step(trainer,model,inputs,*a,**kw)
        sequence=tokens[0].detach().cpu().tolist()
        if view in ("single","pair"):
            assert sequence[:idx+1]==target["raw_tokens"][view][:idx+1]
        Path("decision.json").write_text(json.dumps(dict(target=target["target"],token=sequence[idx],prefix_equal=sequence[:idx]==prefix,
                                                          complete_hash=hashlib.sha256(str(sequence).encode()).hexdigest())))
        if view=="padded_single":raise SystemExit(0)
        return loss,tokens,labels
    CustomTrainer.prediction_step=capture
    native=LogitsProcessorList.__call__
    def observe_scores(self,ids,scores,**kw):
        # Long-form generation re-tokenizes global timestamps after beam decoding.
        # Timestamp IDs in a window may differ from their final global representations.
        lookup=torch.where((ids[:,-1]>=50364) | (ids[:,-1]==prefix[-2]))[0].tolist()
        before=scores[lookup][:,choices].float().cpu().tolist() if lookup else []
        values=native(self,ids,scores,**kw)
        context=sys._getframe(1).f_locals
        for i,row in enumerate(lookup):
            sequence=ids[row].tolist()
            suffix=0
            for a,b in zip(reversed(sequence),reversed(prefix)):
                if a!=b:break
                suffix+=1
            info=dict(beam_row=row,prefix_length=len(sequence),matching_tail=suffix,
                      full_prefix_sha256=hashlib.sha256(str(sequence).encode()).hexdigest(),choices=choices,
                      pre_processor=before[i],post_processor=values[row,choices].float().cpu().tolist())
            if "logits" in context:
                raw=context["logits"][row]
                values_raw,indices=raw[50364:].topk(4)
                info["raw_best_timestamps"]=(indices+50364).tolist()
                info["raw_best_logits"]=values_raw.tolist()
            info["prefix_tail"]=sequence[-14:]
            if "running_beam_scores" in context:
                info["running_score"]=float(context["running_beam_scores"].reshape(-1)[row])
            if "logits" in context:
                info["raw_logits"]=context["logits"][row,choices].float().cpu().tolist()
            with Path("prefix.jsonl").open("a") as f:
                print(json.dumps(info),file=f)
        return values
    LogitsProcessorList.__call__=observe_scores
    sys.argv=receipt["command"][1:]
    runpy.run_path(sys.argv[0],run_name="__main__")

def main():
    import subprocess
    sys.path.insert(0,str(here.parent/"dicow-direct-20261203"))
    import direct
    tree,_,_=direct.install("b")
    for view in views:
        folder=here/"dicow-prefix"/view
        if (folder/"decision.json").exists() and (folder/"native-segments.json").exists():continue
        folder.mkdir(parents=True,exist_ok=True)
        environment=direct.environment(tree,"b",folder)
        with tempfile.TemporaryDirectory(prefix="dcP-") as tmp,(folder/"decode.log").open("w") as log:
            environment.update(TMPDIR=tmp,CUDA_VISIBLE_DEVICES="0")
            subprocess.run([receipt["command"][0],str(Path(__file__).resolve()),view],cwd=folder,env=environment,
                           stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__=="__main__":
    if len(sys.argv)>1:observe(sys.argv[1])
    else:main()
