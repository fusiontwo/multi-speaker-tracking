"""Single-target speech-resampling intervention matched to the archived 304-update fixed-fixture branch."""
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import spatex_crossed_scenes as crossed
from spatex_crossed_scenes import f,s,ds

final_step = 304


def speech(scene, dataset, update, pair):
    # Retain a mixture for its two cue requests. Draw new speech and correct enrollment for each speaker.
    rng = random.Random((update+1)*16+pair+607000)
    speakers = rng.sample(dataset.speaker_ids,2)
    files = [rng.sample(dataset.speaker_utts[sid],2) for sid in speakers]
    voices = [ds._load_wav(pair[0],8000,16000,rng) for pair in files]
    enrolled = [ds._load_wav(pair[1],8000,24000,rng).reshape_as(scene["batch"]["enrollment"]) for pair in files]
    return dict(dry=voices), tuple(enrolled),files


def run():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.70)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    f.overlay.apply_block_checkpointing()
    cfg=s.read(s.CFG)
    metadata=s.read(s.HERE/"preflight.json")
    train=f.scene_table("gate",metadata)
    dev=f.scene_table("validation",metadata)
    dataset=ds.LibriSpeechTSEDataset(**cfg["train_data"],random_seed=230,return_source_components=True)
    dataset.set_epoch(0)
    acoustic=[crossed.capture(dataset,i,row) for i,row in enumerate(metadata["sets"]["gate"]["rows"])]
    model=f.net.Net(**cfg["model_params"]).cuda()
    opt=f.net.optimizer(model,**cfg["optim"])
    scaler=torch.amp.GradScaler("cuda")
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,**cfg["lr_sched"])
    parent=f.OUT.parent/"matched-supervision/single/four/checkpoint.pt"
    ref=here/"spatex-3400/single.json"
    dest=(here.parents[1]/".artifacts/outputs/spatex-speech-resampling-control")
    dest.mkdir(parents=True,exist_ok=True)
    ck=dest/"checkpoint.pt"
    folder=here/"spatex-speech-resampling"
    folder.mkdir(exist_ok=True)
    binding=dict(parent=s.sha(parent),comparison=s.sha(ref),train_manifest=s.sha(s.HERE/"preflight.json"),
        config=s.sha(s.CFG),script=s.sha(Path(__file__)),renderer=s.sha(Path(crossed.__file__)),
        train_helper=s.sha(Path(f.__file__)),torch=str(torch.__version__),cuda=torch.version.cuda,
        source=s.sha(Path(f.net.__file__)),final_step=final_step,official_updates=0)
    state=torch.load(ck if ck.is_file() else parent,map_location="cpu",weights_only=False)
    if ck.is_file():
        assert state["binding"]==binding
        history=state["history"]
    else:
        assert state["global_step"]==3096 and state["binding"]["stage"]=="four" and state["binding"]["arm"]=="single"
        history=[]
    model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"]);scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["cpu_rng"]);torch.cuda.set_rng_state(state["gpu_rng"])
    np.random.set_state(state["numpy_rng"]);random.setstate(state["python_rng"])
    assert state["global_step"]==3096+len(history)
    del state

    def evaluate():
        output=folder/f"dev-{len(history):03d}.json"
        if output.exists():return
        rows=f.evaluate(model,dev,range(16),(-9,0,9))
        quiet=sum(bool(r["quiet_correct"]) for r in rows)
        count=sum(r["quiet_target"] is not None for r in rows)
        assert len(rows)==48 and count==32
        s.dump(output,dict(binding=binding,adam=3096+len(history),checkpoint=s.sha(ck),
                           joint=sum(r["joint"] for r in rows),quiet=quiet,rows=rows))
    if len(history) in (128,final_step):
        evaluate()
    for i in range(len(history),final_step):
        batch,records=[],[]
        for pair in range(4):
            ix=(4*i+pair)%16
            level=(-9,0,9)[(i+pair)%3]
            draw,enrollment,files=speech(train[ix],dataset,i,pair)
            scene=crossed.example(train[ix],acoustic[ix],draw)
            scene["enrollments"]=enrollment
            records.append(dict(room=ix,level=level,utterance_and_enrollment=files,
                images=[s.tensor_hash(v) for v in scene["images"][:2]]))
            for j in (2*pair,2*pair+1):
                data,_=f.batch(scene,(i+j)%2,level,False,False)
                batch.append(data)
        step=3096+i
        torch.manual_seed(81000+step);torch.cuda.manual_seed_all(81000+step)
        assert {int(v["step"]) for v in opt.state.values()}=={step}
        start=time.monotonic()
        result=f.train.train_epoch_accumulated(model,torch.device("cuda"),opt,batch,None,None,
            scaler=scaler,accumulation_steps=8,use_amp=True,amp_dtype=torch.float16,is_main_process=False,
            grad_clip_norm=cfg["grad_clip_norm"],fail_on_nonfinite=True,skip_nonfinite_gradients=False)
        torch.cuda.synchronize()
        assert {int(v["step"]) for v in opt.state.values()}=={step+1} and np.isfinite(result["loss"])
        history.append(dict(step=step+1,loss=result["loss"],samples=records,seconds=time.monotonic()-start))
        s.save_pt(ck,dict(binding=binding,model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),
            scaler=scaler.state_dict(),cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),
            numpy_rng=np.random.get_state(),python_rng=random.getstate(),global_step=step+1,history=history))
        s.dump(folder/"progress.json",dict(adam=step+1,updates=len(history),destination=str(ck),
            model_sha256=s.sha(ck),latest=history[-1],binding=binding))
        if len(history) in (128,final_step):
            evaluate()


if __name__=="__main__":
    run()
