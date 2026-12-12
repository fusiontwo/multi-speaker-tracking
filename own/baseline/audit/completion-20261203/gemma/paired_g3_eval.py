"""Decode the frozen eight-question functional panel with the actual trained adapter."""
import copy
import fcntl
import hashlib
import json
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from real_gates import OUT, SNAP, digest, save

from g3_eval import generation_fields, sha_tensor

def paired_endpoint(result, directory):
    if result.get("status") == "budget-exhausted":
        return None
    tasks = {"T1", "T2", "T3", "T4"}
    panels = result["results"]
    if (result["diagnostic_updates"] != 128 or result["official_sft_updates"] != 0
            or set(panels) != {"val", "test"} or any(set(panel) != tasks for panel in panels.values())):
        raise ValueError("Incomplete paired SFT endpoint")
    counts = [n for panel in panels.values() for n in panel.values()]
    if any(type(n) is not int or not 0 <= n <= 4 for n in counts):
        raise ValueError("Invalid paired test count")
    if min(counts) < 3:
        return None
    ck = Path(result["resume"]).resolve(strict=True)
    if ck.name != "resume.pt" or ck.parent.parent != directory.resolve() or ck.parent.name not in ("training-cpu", "training-cuda"):
        raise ValueError("Unexpected paired checkpoint path")
    if digest(ck) != result["checkpoint"]:
        raise ValueError("Paired checkpoint digest mismatch")
    return dict(checkpoint=str(ck), sha256=result["checkpoint"])


def main():
    result=json.loads((HERE/"counterfactual-result.json").read_bytes())
    receipt=paired_endpoint(result, OUT/"gemma-runs/fixed-question")
    if receipt is None:
        print("Paired development/test threshold not reached; original panel skipped.")
        return
    import torch
    import pllm_gemma3n_licensed as G
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    parent=json.loads((HERE/"kv/g3-training.json").read_bytes())
    assert parent["done"] and parent["global_step"]==5
    assert parent["g2_sha256"]==digest(HERE/"kv/g2.json")
    # One producer per immutable adapter, including runs on a private tmpfs.
    generation_lease=Path(receipt["checkpoint"]).open("rb")
    fcntl.flock(generation_lease,fcntl.LOCK_EX)
    ck=Path(receipt["checkpoint"])
    assert digest(ck)==receipt["sha256"]
    base,tok,fe,tids=G.load_backbone(str(SNAP),"cpu",False)
    S=G.SpatialGemma3n(base,lora=True)
    sys.path.insert(0,str(HERE/"kv"))
    from sharing import install
    install(base.model.language_model)
    state=torch.load(ck,map_location="cpu",weights_only=False,mmap=True)
    binding=json.loads((ck.parent/'binding.json').read_bytes())
    assert binding==state['binding'] and binding['parent']==parent['sha256']
    assert binding['inputs']==digest(HERE/'counterfactual-inputs.json') and binding['kv']==digest(HERE/'kv/sharing.py')
    assert state['next_sample']==8*128 and [r['step'] for r in state['pair_history']]==list(range(6,134))
    lm=base.model.language_model
    params={k:p for k,p in lm.named_parameters() if p.requires_grad}
    assert params.keys()==state["lora"].keys()
    for name,p in params.items():
        p.data=state["lora"][name].detach().float()
    S.proj.load_state_dict(state["proj"],strict=True)
    base.eval()
    S.proj.eval()
    del state
    score_checkpoint(G,base,tok,fe,tids,S,receipt['sha256'],HERE/'g3-after-paired'/receipt['sha256'],
                     {"paired_result":digest(HERE/'counterfactual-result.json')}, "cpu")
    generation_lease.close()


def score_checkpoint(G,base,tok,fe,tids,S,checkpoint_hash,run,provenance,device):
    import numpy as np
    import torch
    import pllm_gemma_run as R
    from panel_scores import score_pair
    base.eval()
    S.proj.eval()
    roster=json.loads((HERE/"g3-roster.json").read_bytes())["heldout"]
    vocab_size=base.config.text_config.vocab_size
    modes=("sft","zero","temporal","different_spatial","rotation_reference","rotation_plus90","query")
    source_modes=("sft","rotate90","rotation_reference","rotation_plus90","query")
    cases={s:R.cases(OUT,"test",s) for s in source_modes}
    cases={k:(sc,{(sid,qi):q for sid,qi,q in items}) for k,(sc,items) in cases.items()}
    chosen={x[0] for pairs in roster.values() for x in pairs}
    store=G.RotationStore("test",{sid:cases["sft"][0][sid] for sid in chosen})
    rotated=copy.copy(store)
    rotated.E=np.load(OUT/"controls/emb-test-rot90.npy",mmap_mode="r")
    rotated.index=json.loads((OUT/"controls/index-test-rot90.json").read_bytes())
    supplemental={mode:R.rotation.Inputs(OUT,"test",mode,store) for mode in R.rotation.PAIR}
    out=run/"g3-predictions"
    out.mkdir(exist_ok=True,parents=True)
    scores={}
    decoded={}
    frontend={}
    for mode in modes:
        rows=[]
        refs={}
        for task,keys in roster.items():
            if mode=="query" and task!="T4":continue
            for i,(sid,qi) in enumerate(keys):
                origin="sft"
                if mode=="query":origin="query"
                if mode.startswith("rotation"):
                    if task=="T4":origin=mode
                    elif mode=="rotation_plus90":origin="rotate90"
                sc,qa=cases[origin]
                q=qa[sid,qi]
                refs[sid]=sc[sid]
                prompt,_=G.encode_example(tok,tids,G.C.PROMPTS[task]["system"],q["user"],None)
                mono=store.eval_mono(sid)
                # The other member of this task's sealed pair supplies the donor.
                donor=keys[1-i][0] if mode=="different_spatial" else sid
                raw=store.spatial(donor)
                if mode=="temporal":raw=raw.flip(0)
                elif origin in supplemental:raw=supplemental[origin].spatial(sid,qi,mono)
                elif origin=="rotate90":raw=rotated.spatial(sid)
                path=out/f"{mode}-{sid}-{qi}.json"
                with torch.inference_mode(), torch.autocast(device,enabled=device=="cuda",dtype=torch.bfloat16):
                    projected=S.proj(raw[None].to(device)).flatten(0,1)
                    if mode=="zero":projected.zero_()
                    binding=dict(adapter_sha256=checkpoint_hash,mode=mode,id=sid,qa=qi,task=task,reference=q["answer"],
                                 user=q["user"],category=q.get("category"),donor=donor,projected_sha256=sha_tensor(projected),
                                 mono_sha256=hashlib.sha256(mono.tobytes()).hexdigest(),
                                 prompt_sha256=hashlib.sha256(np.asarray(prompt,dtype="<i8").tobytes()).hexdigest(),
                                 kv_implementation_sha256=digest(HERE/"kv/sharing.py"))
                    input_key=tuple(binding[k] for k in ("adapter_sha256","kv_implementation_sha256","mono_sha256","prompt_sha256","projected_sha256"))
                    if path.is_file():
                        row=json.loads(path.read_bytes())
                        assert all(row[k]==v for k,v in binding.items())
                        fields=generation_fields(row["generated_token_ids"],tok,tids["eot"],R.MAX_NEW,vocab_size)
                        assert all(row[k]==v for k,v in fields.items())
                        R.validate([row],[(sid,qi,q)])
                    elif input_key in decoded:
                        previous,original=decoded[input_key]
                        fields=generation_fields(original["generated_token_ids"],tok,tids["eot"],R.MAX_NEW,vocab_size)
                        row=dict(**binding,**fields,
                                 identical_input_prediction=previous.name,generation_seconds=0.)
                        R.install(path,R.encoded(row))
                    else:
                        ids=torch.tensor([prompt],device=device)
                        if binding["mono_sha256"] not in frontend:
                            frontend[binding["mono_sha256"]]=G.features(fe,mono)
                        f,m=frontend[binding["mono_sha256"]]
                        S._spatial=(ids==G.SPATIAL_PH,projected)
                        before=S.hook_calls
                        started=time.monotonic()
                        try:
                            output=base.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                                                 input_features=f.to(device,base.dtype),input_features_mask=m.to(device),
                                                 max_new_tokens=R.MAX_NEW,do_sample=False,
                                                 eos_token_id=tids["eot"],pad_token_id=0)
                        finally:
                            S._spatial=None
                        assert S.hook_calls-before==1
                        generated=output[0,len(prompt):].tolist()
                        row=dict(**binding,**generation_fields(generated,tok,tids["eot"],R.MAX_NEW,vocab_size),
                                 generation_seconds=time.monotonic()-started)
                        R.install(path,R.encoded(row))
                    R.validate([row],[(sid,qi,q)])
                    decoded.setdefault(input_key,(path,row))
                rows.append(row)
        scores[mode]=score_pair(rows,refs)
        save(run/"g3-scores.json",scores)
    from paired_verdict import build
    cases=build(out,roster)
    hits={task:sum(row['expected_change']['strictly_prefers_own_on_both'] for row in cases[task]) for task in roster}
    save(run/'g3-verdict.json', dict(checkpoint=checkpoint_hash, **provenance,
        roster=digest(HERE/'g3-roster.json'), cases=cases, hits=hits, all_eight_expected_changes=sum(hits.values())==8,
        official_sft_measured_cells=0))

if __name__=='__main__':
    main()
