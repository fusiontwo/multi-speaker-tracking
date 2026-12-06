"""Run the three matched fixed-4 arms and score full waveforms on CPU."""
import hashlib
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
COR = HERE.parents[1] / "spatex-full-pair-training/direction/corrected"
sys.path.insert(0,str(COR))
import local as c
import torch
import numpy as np
from gates import si_snr
from outcome import score
sys.path.insert(0,str(COR.parent))
from enrolled_activity import paired_batch


def path_digest(p):
    return c.sha(p)


def train_arm(arm, model, net, scenes, cfg, folder, fingerprint):
    from src.training.train import train_epoch_accumulated
    start = c.get_pt(c.PARENT/"inputs/hold3.pt", c.HOLD)
    model.load_state_dict(start["model_state_dict"])
    opt = net.optimizer(model, **cfg["optim"])
    opt.load_state_dict(start["optim_state_dict"])
    resume = folder/"resume.pt"
    rows = []
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        assert state["fingerprint"] == fingerprint and state["arm"] == arm
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        rows = state["rows"]
        assert [r["step"] for r in rows] == list(range(2841,2841+len(rows)))
        assert {int(v["step"]) for v in opt.state.values()} == {2840+len(rows)}
        torch.set_rng_state(state["rng"])
    for j in range(len(rows),12):
        idx = j%4
        chosen = c.targets("standard" if arm=="standard" else "paired", j)
        batch = [(paired_batch if arm=="corrected" else c.route)(scenes[idx],t) for t in chosen]
        torch.manual_seed(8000+j)
        norms = []
        hooks = []
        for name,p in model.named_parameters():
            if name.startswith("azim_embedding."):
                hooks.append(p.register_hook(lambda grad: norms.append(float(grad.detach().norm())**2)))
        try:
            row=train_epoch_accumulated(model,torch.device("cpu"),opt,batch,None,None,
                    scaler=torch.amp.GradScaler("cpu",enabled=False),accumulation_steps=2,use_amp=False,
                    is_main_process=False,grad_clip_norm=cfg["grad_clip_norm"],fail_on_nonfinite=True,
                    skip_nonfinite_gradients=False)
        finally:
            for hook in hooks:
                hook.remove()
        assert {int(s["step"]) for s in opt.state.values()}=={2841+j}
        assert norms and np.isfinite(norms).all() and math.isfinite(row["loss"])
        rows.append(dict(step=2841+j,ids=chosen,seed=8000+j,loss=row["loss"],
                         directional_microbatch_grad_l2=math.sqrt(sum(norms))))
        c.save_pt(resume,dict(model=model.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                              rows=rows,arm=arm,fingerprint=fingerprint,next_presentation=2*len(rows)))
        c.dump(folder/"updates.json",rows)
    c.save_pt(folder/"endpoint.pt",dict(model_state_dict=model.state_dict(),optim_state_dict=opt.state_dict()))
    c.dump(folder/"trained.json",dict(sha256=c.sha(folder/"endpoint.pt"),fingerprint=fingerprint,updates=12))


def evaluate(model,scenes,group,folder,fingerprint):
    model.eval()
    rows=[]
    with torch.inference_mode():
        for i,s in enumerate(scenes):
            meta=group["rows"][i]
            file=folder/f"dev-{meta['i']}.json"
            if file.exists():
                cached=c.read(file)
                assert cached["fingerprint"]==fingerprint and cached["row"]["mix"]==meta["mix"]
                rows.append(cached["row"])
                continue
            b=s["batch"]
            ref=s["images"][:,0].double().numpy()
            mix=b["mixture"][0,0].double().numpy()
            baseline=[float(si_snr(mix,t)) for t in ref]
            donor=scenes[(i+group["offset"])%len(scenes)]["cues"]
            cues=[*s["cues"],torch.zeros_like(donor[0]),donor[0],donor[1]]
            predictions={}
            for key,cue in zip(("0","1","2","zero","shuffle0","shuffle1"),cues,strict=True):
                act=[]
                hook=model.activity_head.register_forward_hook(lambda _,a,z:act.append(z.detach()))
                try:
                    y=model(b["mixture"],None,b["enrollment"],cue[None],
                            mic_mask=b["mic_mask"],mic_xyz=b["mic_xyz"])
                finally:
                    hook.remove()
                z=act[0]
                activity=model._compute_oracle_activity(s["images"][:1],b["mic_mask"],z.shape[-1])
                wav=y[0,0].double().numpy()
                scores=[float(si_snr(wav,t)) for t in ref]
                corr=(ref@wav)**2 / ((ref**2).sum(1)*(wav@wav))
                independent=10*np.log10(corr/(1-corr))
                np.testing.assert_allclose(scores,independent,atol=1e-7,rtol=1e-9)
                predictions[key]=dict(si_snr=scores,si_snri=(np.array(scores)-baseline).tolist(),
                    leakage=float(si_snr(wav,ref[1]+ref[2])),enrolled_activity_bce=float(
                    torch.nn.functional.binary_cross_entropy_with_logits(z,activity)),
                    activity_correct=int(((z>0)==(activity>0.5)).sum()),activity_total=activity.numel(),
                    wave=c.tensor_hash(y),cue=c.tensor_hash(cue))
            row=dict(scene=i,dataset_index=meta["i"],mix=meta["mix"],baseline=baseline,cues=predictions)
            rows.append(row)
            c.dump(file,dict(fingerprint=fingerprint,row=row))
    return score(rows,group["rows"])


def main():
    import overlay
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(230)
    ds,net=c.modules()
    overlay.apply_block_checkpointing()
    cfg=c.read(c.CFG)
    meta=c.read(COR/"preflight.json")
    groups={}
    for split in ("gate","heldout"):
        sampler=c.dataset(ds,split)
        rows=meta["groups"][split]["rows"]
        groups[split]=[]
        for r in (rows[:4] if split=="gate" else rows):
            s=c.render(sampler,r["i"])
            assert dict(i=r["i"],**c.record(s))==r
            groups[split].append(s)
    common=[c.sha(p) for p in [Path(__file__), HERE/"registration.md",COR/"preflight.json", c.CFG,
                               c.LOCAL/c.MODEL,c.LOCAL/c.DATA]]
    reports={}
    for arm in ("corrected","standard","paired","release85"):
        folder=HERE/arm
        folder.mkdir(exist_ok=True)
        fingerprint=hashlib.sha256(repr([arm,common,c.HOLD,c.RELEASE]).encode()).hexdigest()
        m=net.Net(**cfg["model_params"])
        if arm=="release85":
            m.load_state_dict(c.get_pt(c.TREE/"checkpoints/spatex_variable.pt",c.RELEASE)["model_state_dict"])
            digest=c.RELEASE
        else:
            if not (folder/"trained.json").exists():
                train_arm(arm,m,net,groups["gate"],cfg,folder,fingerprint)
            rec=c.read(folder/"trained.json")
            assert rec["fingerprint"]==fingerprint
            digest=rec["sha256"]
            m.load_state_dict(c.get_pt(folder/"endpoint.pt",digest)["model_state_dict"])
        reports[arm]=evaluate(m,groups["heldout"],meta["groups"]["heldout"],folder,fingerprint+digest)
        c.dump(HERE/"scores.json",reports)
        if os.environ.get("MATCHED_THROUGH_ARM") == arm:
            break
    assert not torch.cuda.is_initialized()


if __name__=="__main__":
    main()
