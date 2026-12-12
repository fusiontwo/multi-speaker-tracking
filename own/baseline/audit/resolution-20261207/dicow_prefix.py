"""Observe the native long-form beam states at the registered first differing timestamp."""
import copy
from contextlib import ExitStack
from unittest.mock import patch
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
installation=os.environ.get("DICOW_REPLAY_INSTALLATION","b")
assert installation in ("a","b")
receipt=json.loads((here.parent/"completion-20261203/dicow/recovery/verified"/f"nsf-diar-{installation}.json").read_text())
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
    target_window={}
    full_decoder=os.environ.get("DICOW_FULL_DECODER")=="1"
    residual=os.environ.get("DICOW_RESIDUAL_WINDOW")=="1"
    segments=json.loads((here/"dicow-prefix/single/native-segments.json").read_bytes()) if residual else None
    targeted=os.environ.get("DICOW_FORCE_WINDOW")=="1" or full_decoder
    def capture(trainer,model,inputs,*a,**kw):
        if view=="padded_single":
            # Apply the original collator to the real pair, then decode its target row alone.
            for k,v in list(inputs.items()):
                if hasattr(v,"shape") and v.ndim and v.shape[0]==2 or isinstance(v,(list,tuple)) and len(v)==2:
                    inputs[k]=v[:1]
        if os.environ.get("DICOW_RESPECT_FRAME_MASK")=="1":
            sys.path.insert(0,str(root))
            from research_baseline.inference.dicow_recording import respect_longform_frame_mask
            respect_longform_frame_mask(model)
        if targeted:
            import inspect
            fallback=model.generate_with_fallback
            signature=inspect.signature(fallback)
            def window(*a,**kw):
                values=signature.bind(*a,**kw).arguments
                rows=values["batch_idx_map"]
                seek=values["seek"]
                wanted_seek=11484
                if residual:
                    segment=segments[52]
                    begin=values["generation_config"].no_timestamps_token_id+1
                    wanted_seek=round(100*(segment["start"]-.02*(segment["tokens"][0]-begin)))
                match=int(rows[0])==0 and int(seek[0])==wanted_seek
                target_window.clear()
                if match:
                    prompt=values["decoder_input_ids"]
                    # This is the actual prefix explicitly forced by the native long-form driver.
                    assert prompt[0].tolist()==[50258,50259,50360]
                    def sha(v):
                        return hashlib.sha256(v.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()
                    target_window.update(prompt=prompt[0].tolist(),seek=wanted_seek,
                                         features_sha256=sha(values["segment_input"][0]),steps=[])
                with ExitStack() as handlers:
                    if residual and match:
                        target_window["word_beams"]=[]
                        target_window["attention_frames"]=values["attention_mask"].sum(-1).cpu().tolist()
                        valid=min(values["segment_input"].shape[-1],target_window["attention_frames"][0]-wanted_seek)
                        acoustic=values["segment_input"][0]
                        target_window["valid_features_sha256"]=sha(acoustic[:,:valid])
                        target_window["pad_features_sha256"]=sha(acoustic[:,valid:])
                        target_window["pad_nonzero"]=int(torch.count_nonzero(acoustic[:,valid:]))
                        prepare=model.prepare_kwargs_for_generate
                        def track_mask(*args,**kwargs):
                            prepared,mask=prepare(*args,**kwargs)
                            target_window["stno_mask_sha256"]=sha(prepared["stno_mask"][0])
                            return prepared,mask
                        handlers.enter_context(patch.object(model,"prepare_kwargs_for_generate",track_mask))
                    if (match or full_decoder) and os.environ.get("DICOW_LINEAR_PROBE"):
                        variant=os.environ["DICOW_LINEAR_PROBE"]
                        assert variant in ("native","per_speaker","cross_attention","cross_and_linear","all_decoder_attention_and_linear")
                        group_size=values["generation_config"].num_beams
                        assert group_size==5
                        if match:
                            target_window.update(beam_group_size=group_size,linear_mode=variant,linear_calls=[])
                        def instrument(layer_name,original):
                            def call(x):
                                split=(variant in ("per_speaker","cross_and_linear","all_decoder_attention_and_linear") and x.ndim==3 and x.shape[0]>group_size
                                       and x.shape[0]%group_size==0)
                                out=torch.cat([original(z) for z in x.split(group_size)],0) if split else original(x)
                                if match and not target_window["steps"]:
                                    target_window["linear_calls"].append(dict(name=layer_name,shape=list(x.shape),
                                        split=split,input_sha256=sha(x[0]),output_sha256=sha(out[0])))
                                return out
                            return call
                        if variant in ("cross_attention","cross_and_linear","all_decoder_attention_and_linear"):
                            from transformers.models.whisper import modeling_whisper as whisper
                            kinds = (".encoder_attn",".self_attn") if variant=="all_decoder_attention_and_linear" else (".encoder_attn",)
                            cross={m for n,m in model.named_modules() if n.endswith(kinds) and ".decoder." in n}
                            assert cross and all(isinstance(m,whisper.WhisperAttention) for m in cross)
                            if match:
                                target_window["cross_attention_calls"]=[]
                            def grouped_attention(fn,backend):
                                def apply(module,q,k,v,mask,**opts):
                                    if module not in cross or q.shape[0]<=group_size:
                                        return fn(module,q,k,v,mask,**opts)
                                    assert q.shape[0]==k.shape[0]==v.shape[0] and q.shape[0]%group_size==0
                                    assert not opts.get("output_attentions") and opts.get("head_mask") is None
                                    outputs=[];weights=[]
                                    for off in range(0,q.shape[0],group_size):
                                        ix=slice(off,off+group_size)
                                        subset=mask
                                        if mask is not None and mask.shape[0]!=1:
                                            assert mask.shape[0]==q.shape[0]
                                            subset=mask[ix]
                                        value,w=fn(module,q[ix],k[ix],v[ix],subset,**opts)
                                        outputs.append(value)
                                        if w is not None:weights.append(w)
                                    if match and not target_window["steps"]:
                                        target_window["cross_attention_calls"].append(dict(backend=backend,
                                            q=sha(q[0]),k=sha(k[0]),v=sha(v[0]),mask=sha(mask[0]) if mask is not None else None,
                                            output=sha(outputs[0][0])))
                                    return torch.cat(outputs,0),torch.cat(weights,0) if weights else None
                                return apply
                            interface=whisper.ALL_ATTENTION_FUNCTIONS
                            class GroupedInterfaces:
                                def __getitem__(self,key):
                                    return grouped_attention(interface[key],key)
                            handlers.enter_context(patch.object(whisper,"ALL_ATTENTION_FUNCTIONS",GroupedInterfaces()))
                            handlers.enter_context(patch.object(whisper,"eager_attention_forward",grouped_attention(
                                whisper.eager_attention_forward,"eager")))
                        for name,module in model.named_modules():
                            if isinstance(module,torch.nn.Linear) and ("decoder." in name or name.endswith("proj_out")):
                                handlers.enter_context(patch.object(module,"forward",instrument(name,module.forward)))
                    result=fallback(*a,**kw)
                if match:
                    target_window["selected_tokens"]=result[0][0].tolist()
                    Path("forced-window.json").write_text(json.dumps(target_window))
                    if not full_decoder:
                        raise SystemExit(0)
                return result
            model.generate_with_fallback=window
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
        if full_decoder:
            raw = tokens.detach().cpu().tolist()
            finished = []
            eos = model.generation_config.eos_token_id
            end_ids = set(eos if isinstance(eos,list) else [eos])
            for row in raw:
                end = next((n+1 for n,v in enumerate(row) if v in end_ids),len(row))
                finished.append(row[:end])
            Path("full-tokens.json").write_text(json.dumps(dict(target=target["target"],partner=target["partner"],
                tokenizer_eos=sorted(end_ids),tokens=finished)))
            return loss,tokens,labels
        if view in ("single","pair"):
            assert sequence[:idx+1]==target["raw_tokens"][view][:idx+1]
        Path("decision.json").write_text(json.dumps(dict(target=target["target"],token=sequence[idx],prefix_equal=sequence[:idx]==prefix,
                                                          complete_hash=hashlib.sha256(str(sequence).encode()).hexdigest())))
        if view=="padded_single":raise SystemExit(0)
        return loss,tokens,labels
    CustomTrainer.prediction_step=capture
    native=LogitsProcessorList.__call__
    def observe_scores(self,ids,scores,**kw):
        if full_decoder and not target_window:
            return native(self,ids,scores,**kw)
        if targeted:
            context=sys._getframe(1).f_locals
            if residual and target_window:
                suffix=segments[52]["tokens"][:3]
                relevant=[i for i in range(min(5,len(ids))) if ids[i,-len(suffix):].tolist()==suffix]
                if relevant:
                    words=[1237,884]
                    values=native(self,ids,scores,**kw)
                    for i in relevant:
                        beam=context["running_beam_scores"].reshape(-1)[i]
                        target_window["word_beams"].append(dict(prefix=ids[i].tolist(),
                            beam_index=i,running_score=float(beam),word_ids=words,
                            raw=context["logits"][i,words].tolist(),processed=values[i,words].tolist()))
                    return values
            if target_window and ids.shape[-1]==len(target_window["prompt"]):
                margin_ids=[50377,50378]
                raw=context["logits"][0,margin_ids].tolist()
                initial=scores[0,margin_ids].tolist()
                processed=native(self,ids,scores,**kw)
                encoder=context["model_inputs"]["encoder_outputs"].last_hidden_state[0]
                raw_encoder=encoder.detach().contiguous().view(torch.uint8).cpu().numpy()
                target_window["steps"].append(dict(prefix=ids[0].tolist(),timestamp_ids=margin_ids,
                    raw=raw,logp=initial,processed=processed[0,margin_ids].tolist(),
                    encoder_sha256=hashlib.sha256(raw_encoder.tobytes()).hexdigest()))
                return processed
            return native(self,ids,scores,**kw)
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
    tree,_,_=direct.install(installation)
    variant=os.environ.get("DICOW_LINEAR_PROBE")
    residual=os.environ.get("DICOW_RESIDUAL_WINDOW")=="1"
    for view in (("single",) if os.environ.get("DICOW_MASK_SINGLETON_ONLY")=="1" else ("single","pair") if residual else ("pair",) if variant in ("per_speaker","cross_attention","cross_and_linear","all_decoder_attention_and_linear") else ("single","pair") if variant else views):
        folder=(here/"dicow-decoder"/variant/view) if variant else here/"dicow-prefix"/view
        if os.environ.get("DICOW_FULL_DECODER")=="1":
            group="dicow-mask" if os.environ.get("DICOW_RESPECT_FRAME_MASK")=="1" else "dicow-residual" if residual else "dicow-full"
            if os.environ.get("DICOW_MASK_SINGLETON_ONLY")=="1":
                group=f"dicow-mask-native-{installation}"
            folder=here/group/variant/view
            if (folder/"full-tokens.json").exists() and any(folder.rglob("tcp_wer_hyp.json")):continue
        elif os.environ.get("DICOW_FORCE_WINDOW")=="1":
            if (folder/"forced-window.json").exists():continue
        elif (folder/"decision.json").exists() and (folder/"native-segments.json").exists():continue
        folder.mkdir(parents=True,exist_ok=True)
        environment=direct.environment(tree,installation,folder)
        with tempfile.TemporaryDirectory(prefix="dcP-") as tmp,(folder/"decode.log").open("w") as log:
            environment.update(TMPDIR=tmp,CUDA_VISIBLE_DEVICES="0")
            subprocess.run([receipt["command"][0],str(Path(__file__).resolve()),view],cwd=folder,env=environment,
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        if os.environ.get("DICOW_FORCE_WINDOW")=="1" and not (folder/"forced-window.json").is_file():
            raise RuntimeError(f"No native timestamp window captured in {folder}")

if __name__=="__main__":
    if len(sys.argv)>1:observe(sys.argv[1])
    else:main()
