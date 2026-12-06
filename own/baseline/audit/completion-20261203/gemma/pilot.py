"""Pilot on actual licensed weights, verifying the fixed list before opening the optimizer."""
import json
from pathlib import Path
import os
import sys
import time
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from real_gates import ART, SNAP, OUT, digest, save
sys.path.insert(0,str(HERE/"pilot-code"))


def prepare():
    import pllm_gemma_run as R
    import pllm_common as C
    import pllm_train as T
    from types import SimpleNamespace
    plan=json.loads((HERE/"g3-plan.json").read_bytes())
    train=R.read_scenes(OUT/"data/specs-train.jsonl")
    groups=T.stage_examples(plan,T.pools(SimpleNamespace(scenes=train)))
    train_cases=[dict(counts=group["counts"],examples=group["examples"]) for group in groups]
    assert sum(len(g["examples"]) for g in groups)==40
    _,regular=R.cases(OUT,"test","sft")
    normal={(sid,qi):q for sid,qi,q in regular}
    selections={}
    for task in ("T1","T2","T3","T4"):
        mode="rotation_plus90" if task=="T4" else "rotate90"
        _,rot=R.cases(OUT,"test",mode)
        if task=="T4":
            _,refs=R.cases(OUT,"test","rotation_reference")
            origin={(sid,qi):q for sid,qi,q in refs}
        else:
            origin=normal
        candidates=sorted((sid,qi) for sid,qi,q in rot if q["task"]==task and (sid,qi) in origin and
                    (origin[sid,qi]["answer"]==q["answer"] if task=="T4" else origin[sid,qi]["answer"]!=q["answer"]))
        if task=="T4":
            scenes=R.read_scenes(OUT/"data/specs-test.jsonl")
            candidates=[(sid,qi) for sid,qi in candidates if R.changed_query(scenes[sid],normal[sid,qi]) is not None]
        chosen=[]
        for key in candidates:
            if all(k[0]!=key[0] for k in chosen):
                chosen.append(key)
            if len(chosen)==2:break
        assert len(chosen)==2,(task,len(candidates))
        selections[task]=chosen
    assert not ({sid for group in groups for sid,_ in group["examples"]}&{sid for vals in selections.values() for sid,_ in vals})
    result=dict(stages=train_cases,heldout=selections,plan_sha256=digest(HERE/"g3-plan.json"))
    target=HERE/"g3-roster.json"
    if target.exists():
        assert json.loads(json.dumps(result))==json.loads(target.read_bytes())
    else:
        save(target.name,result)


def main():
    prepare()
    if "--prepare-only" in sys.argv:
        return
    import torch
    import importlib.util
    module_path = HERE/"pilot-code/pllm_gemma3n.py"
    spec = importlib.util.spec_from_file_location("bound_gemma_native", module_path)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    assert Path(model.__file__).resolve() == module_path.resolve()
    while not (HERE/"g2.json").exists():
        time.sleep(20)
    evidence=json.loads((HERE/"g2.json").read_bytes())
    assert evidence["g1_sha256"]==digest(HERE/"g1.json") and evidence["frozen_with_grad"]==0
    while not (HERE/"g3-roster.json").is_file():
        time.sleep(10)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    out=OUT/"gemma-runs"/SNAP.name.split("@")[1]/"g3-cpu-bound-five-updates/train"
    while True:
        ck=out/"resume.pt"
        before=0
        if ck.is_file():
            state=torch.load(ck,map_location="cpu",weights_only=False)["state"]
            if state["done"]:
                save("g3-training.json",dict(checkpoint=str(ck),sha256=digest(ck),**state))
                return
            before=state["global_step"]
        model.cmd_train(["--licensed","--model-dir",str(SNAP),"--device","cpu","--plan",str(HERE/"g3-plan.json"),
                         "--out",str(out),"--max-minutes","230"])
        state=torch.load(ck,map_location="cpu",weights_only=False)["state"]
        if state["global_step"]<=before:
            raise RuntimeError("No completed optimizer update")


if __name__=='__main__':
    if '--prepare-only' in sys.argv or '--memory-guarded' in sys.argv:
        main()
    else:
        from memory_guard import guard
        guard(Path(__file__).resolve(),sys.argv[1:])
