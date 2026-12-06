"""Decode the frozen eight-question functional panel with the actual trained adapter."""
import copy
import fcntl
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from real_gates import OUT, SNAP, digest, save

def sha_tensor(t):
    return hashlib.sha256(t.detach().float().cpu().numpy().tobytes()).hexdigest()

def generation_fields(token_ids, tokenizer, eot, limit, vocab_size):
    if not 0 < len(token_ids) <= limit or any(type(i) is not int or not 0 <= i < vocab_size for i in token_ids):
        raise ValueError('Invalid generated token sequence')
    ended = token_ids[-1] == eot
    if eot in token_ids[:-1] or (not ended and len(token_ids) < limit):
        raise ValueError('Unexpected termination of greedy generation')
    content = token_ids[:-1] if ended else token_ids
    return dict(generated_token_ids=token_ids, prediction=tokenizer.decode(content, skip_special_tokens=True),
                new_tokens=len(content), reached_eot=ended)

def yield_for_fixed4():
    # The interrupted paired control has a committed optimizer position and was
    # already first in line before the full-model memory guard admitted Gemma.
    if (HERE.parent/'spatex/paired/dev-31.json').exists():
        return False
    state=subprocess.check_output(['systemctl','--user','show','spatex-cpu-checkpointed-controls-1203',
                                   '--property=ActiveState','--value'],text=True).strip()
    if state not in ('active','activating','reloading'):
        return False
    unit='phasecoder-held-g3-after-fixed4-1203'
    state=subprocess.check_output(['systemctl','--user','show',unit,'--property=ActiveState','--value'],
                                  text=True).strip()
    if state not in ('active','activating','reloading'):
        subprocess.run(['systemd-run','--user','--collect','--unit='+unit,
                        '--property=WorkingDirectory='+str(HERE.parents[2]),
                        '--property=MemoryHigh=14G','--property=MemoryMax=18G','--property=MemorySwapMax=0',
                        '--property=Nice=12','/bin/bash',str(HERE/'held_dispatch.sh')],check=True)
    save('kv/held-dispatch.json',dict(unit=unit,training_receipt_sha256=digest(HERE/'kv/g3-training.json')))
    return True

def main():
    import torch
    import numpy as np
    import pllm_gemma3n_licensed as G
    import pllm_gemma_run as R
    from panel_scores import score_pair
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    receipt=json.loads((HERE/"kv/g3-training.json").read_bytes())
    assert receipt["done"] and receipt["global_step"]==5
    assert receipt["g2_sha256"]==digest(HERE/"kv/g2.json")
    # One producer per immutable adapter, including runs on a private tmpfs.
    generation_lease=Path(receipt["checkpoint"]).open("rb")
    fcntl.flock(generation_lease,fcntl.LOCK_EX)
    if '--prepare-only' not in sys.argv:
        independent=HERE.parents[2]/'.artifacts/env/dicow-independent/bin/python'
        subprocess.run([str(independent),'-IB',str(HERE/'kv/check_optimizer.py')],check=True)
        checks=json.loads((HERE/'kv/optimizer-paths.json').read_bytes())['corrected']
        assert checks[-1]['step']==5 and checks[-1]['checkpoint_sha256']==receipt['sha256']
    roster=json.loads((HERE/"g3-roster.json").read_bytes())["heldout"]
    ck=Path(receipt["checkpoint"])
    assert digest(ck)==receipt["sha256"]
    base,tok,fe,tids=G.load_backbone(str(SNAP),"cpu",False)
    vocab_size=base.config.text_config.vocab_size
    S=G.SpatialGemma3n(base,lora=True)
    sys.path.insert(0,str(HERE/"kv"))
    from sharing import install
    install(base.model.language_model)
    state=torch.load(ck,map_location="cpu",weights_only=False)
    assert state["state"]["done"] and state["revision"]==SNAP.name.split("@")[1]
    lm=base.model.language_model
    params={k:p for k,p in lm.named_parameters() if p.requires_grad}
    assert params.keys()==state["lora"].keys()
    for name,p in params.items():
        p.data=state["lora"][name].detach().float()
    S.proj.load_state_dict(state["proj"],strict=True)
    base.eval()
    S.proj.eval()
    del state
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
    out=HERE/"g3-predictions"
    out.mkdir(exist_ok=True)
    ram_path=HERE/"ram-panel.path"
    ram_outputs=None
    if ram_path.is_file():
        stage=Path(ram_path.read_text().strip())
        assert stage.parent==Path('/dev/shm')
        ram_outputs=stage/'view/g3-predictions'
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
                with torch.inference_mode():
                    projected=S.proj(raw[None]).flatten(0,1)
                    if mode=="zero":projected.zero_()
                    binding=dict(adapter_sha256=receipt["sha256"],mode=mode,id=sid,qa=qi,task=task,reference=q["answer"],
                                 user=q["user"],category=q.get("category"),donor=donor,projected_sha256=sha_tensor(projected),
                                 mono_sha256=hashlib.sha256(mono.tobytes()).hexdigest(),
                                 prompt_sha256=hashlib.sha256(np.asarray(prompt,dtype="<i8").tobytes()).hexdigest(),
                                 kv_implementation_sha256=digest(HERE/"kv/sharing.py"))
                    input_key=tuple(binding[k] for k in ("adapter_sha256","kv_implementation_sha256","mono_sha256","prompt_sha256","projected_sha256"))
                    restored=path
                    if not restored.is_file() and ram_outputs is not None and (ram_outputs/path.name).is_file():
                        restored=ram_outputs/path.name
                    if restored.is_file():
                        row=json.loads(restored.read_bytes())
                        assert all(row[k]==v for k,v in binding.items())
                        fields=generation_fields(row["generated_token_ids"],tok,tids["eot"],R.MAX_NEW,vocab_size)
                        assert all(row[k]==v for k,v in fields.items())
                        R.validate([row],[(sid,qi,q)])
                        if restored!=path:
                            R.install(path,R.encoded(row))
                    elif input_key in decoded:
                        previous,original=decoded[input_key]
                        fields=generation_fields(original["generated_token_ids"],tok,tids["eot"],R.MAX_NEW,vocab_size)
                        row=dict(**binding,**fields,
                                 identical_input_prediction=previous.name,generation_seconds=0.)
                        R.install(path,R.encoded(row))
                    else:
                        ids=torch.tensor([prompt])
                        if binding["mono_sha256"] not in frontend:
                            frontend[binding["mono_sha256"]]=G.features(fe,mono)
                        f,m=frontend[binding["mono_sha256"]]
                        S._spatial=(ids==G.SPATIAL_PH,projected)
                        before=S.hook_calls
                        started=time.monotonic()
                        try:
                            output=base.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                                                 input_features=f.to(base.dtype),input_features_mask=m,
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
        save("g3-scores.json",scores)
    generation_lease.close()

if __name__=='__main__':
    if '--held-stage' in sys.argv:
        from memory_guard import guard
        guard(Path(__file__),['--after-fixed4'])
    elif '--prepare-only' in sys.argv or '--after-fixed4' in sys.argv:
        main()
    elif '--memory-guarded' in sys.argv:
        if not yield_for_fixed4():
            main()
    else:
        subprocess.run([sys.executable,"-IB",str(HERE/"kv/sequence.py")],check=True)
