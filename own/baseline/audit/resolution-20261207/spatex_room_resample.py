"""Exchange the physical room at fixed cue, speech, enrollment, RMS, optimizer and budget."""
import argparse
import hashlib
from pathlib import Path
import random
import sys
from unittest.mock import patch

import numpy as np
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here))
import spatex_speech_resample as control
from spatex_arrival import module
from spatex_crossed_scenes import f, s, ds


def render(dataset, renderer, scene, dry, angles, seed):
    captured={}
    responses_for_mix=[]
    def rir(bearings, **kwargs):
        responses=renderer._generate_room_rirs(bearings,**kwargs)
        assert not kwargs["return_direct"] and len(responses)==2
        responses_for_mix.extend(responses)
        captured.update(room_dim=kwargs["room_dim"],rt60=kwargs["rt60"],distance=kwargs["source_distance"],
                        rir_sha256=[hashlib.sha256(x.tobytes()).hexdigest() for x in responses])
        return responses
    xyz=scene["batch"]["mic_xyz"][0,scene["batch"]["mic_mask"][0].bool()]
    with patch.object(ds,"_generate_room_rirs",rir):
        dataset._spatialize_reverb(dry[0],[dry[1]],angles,random.Random(seed),xyz)
    # Use the same source convolution and RMS matching as the fixed-room speech control.
    # The data generator's sampled SIR is intentionally superseded by the paired levels.
    room=dict(angles=angles,rir=responses_for_mix)
    return control.crossed.example(scene,room,dict(dry=dry)),captured


def run(new_directions=False):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.cuda.set_per_process_memory_fraction(.70)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    torch.use_deterministic_algorithms(True,warn_only=True)
    f.overlay.apply_block_checkpointing()
    cfg=s.read(s.CFG)
    manifest=s.read(s.HERE/"preflight.json")
    train=f.scene_table("gate",manifest)
    dev=f.scene_table("validation",manifest)
    ds_train=ds.LibriSpeechTSEDataset(**cfg["train_data"],random_seed=230,return_source_components=True)
    ds_train.set_epoch(0)
    contract=s.read(here/"spatex-source.json")
    src=Path(contract["source"])/"src/training/dataset.py"
    assert s.sha(src)==contract["source_after"]["src/training/dataset.py"]
    renderer=module("verified_radial_renderer",src)
    parent=f.OUT.parent/"matched-supervision/single/four/checkpoint.pt"
    label="spatex-direction-resampling" if new_directions else "spatex-room-resampling"
    folder=here/label
    folder.mkdir(exist_ok=True)
    ck=s.ART/"outputs"/(label+"-control")/"checkpoint.pt"
    ck.parent.mkdir(exist_ok=True)
    complete=folder/"dev-304.json"
    if complete.exists():
        assert s.read(complete)["checkpoint"]==s.sha(ck)
        return
    comp=s.read(here/"spatex-speech-resampling/progress.json")
    assert s.sha(Path(comp["destination"]))==comp["model_sha256"] and comp["updates"]==304
    history=torch.load(comp["destination"],map_location="cpu",weights_only=False)["history"]
    binding=dict(parent=s.sha(parent),speech_control=comp["model_sha256"],repaired_renderer=s.sha(src),
                 scope=s.sha(Path(__file__)),training_helper=s.sha(Path(control.__file__)),
                 train_manifest=s.sha(s.HERE/"preflight.json"),cfg=s.sha(s.CFG),official_updates=0)
    if new_directions:
        comparator=s.read(here/"spatex-room-resampling/progress.json")
        comparator_ck=Path(comparator["checkpoint"])
        assert comparator["updates"]==304 and s.sha(comparator_ck)==comparator["checkpoint_sha256"]
        saved_control=torch.load(comparator_ck,map_location="cpu",weights_only=False)
        assert saved_control["binding"]["parent"]==binding["parent"]
        matched_rooms=saved_control["room_draws"]
        del saved_control
        binding["matched_rooms_sha256"]=comparator["checkpoint_sha256"]
    state=torch.load(ck if ck.exists() else parent,map_location="cpu",weights_only=False)
    if ck.exists():
        assert state["binding"]==binding
    else:
        assert state["global_step"]==3096 and binding["parent"]==comp["binding"]["parent"]
    model=f.net.Net(**cfg["model_params"]).cuda()
    opt=f.net.optimizer(model,**cfg["optim"])
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,**cfg["lr_sched"])
    scaler=torch.amp.GradScaler("cuda")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    torch.set_rng_state(state["cpu_rng"])
    torch.cuda.set_rng_state(state["gpu_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    start=state["global_step"]-3096
    draws=state.get("room_draws",[])
    assert len(draws)==4*start
    del state

    def evaluate(count):
        rows=f.evaluate(model,dev,range(16),(-9,0,9))
        other_dir="spatex-room-resampling" if new_directions else "spatex-speech-resampling"
        other=s.read(here/other_dir/f"dev-{count:03d}.json")
        assert [ (r["scene"],r["level"],r["quiet_target"]) for r in rows ]==[
                (r["scene"],r["level"],r["quiet_target"]) for r in other["rows"]]
        quiet=[r for r in rows if r["quiet_target"] is not None]
        assert len(rows)==48 and len(quiet)==32
        comparison_key="fixed_direction_control" if new_directions else "fixed_room_control"
        report=dict(adam=3096+count,checkpoint=s.sha(ck),binding=binding,
            joint=sum(r["joint"] for r in rows),quiet=sum(bool(r["quiet_correct"]) for r in quiet),rows=rows)
        report[comparison_key]=dict(joint=other["joint"],quiet=other["quiet"],checkpoint=other["checkpoint"])
        if new_directions:
            report["different_encoded_bearings"]=len({round(a)%360 for r in draws for a in r["angles"]})
        s.dump(folder/f"dev-{count:03d}.json",report)

    if start in (128,304) and not (folder/f"dev-{start:03d}.json").is_file():
        evaluate(start)
    for i in range(start,304):
        batch=[]
        for j,prior in enumerate(history[i]["samples"]):
            ix=(4*i+j)%16
            draw,enroll,files=control.speech(train[ix],ds_train,i,j)
            assert prior["room"]==ix and prior["utterance_and_enrollment"]==files
            angles=manifest["sets"]["gate"]["rows"][ix]["azimuths"][:2]
            seed=607120000+i*4+j
            if new_directions:
                angles=ds_train._sample_azimuths(2,random.Random(607200000+i*4+j))
            scene,record=render(ds_train,renderer,train[ix],draw["dry"],angles,seed)
            if new_directions:
                original=matched_rooms[i*4+j]
                assert original["seed"]==seed and original["cue_scene"]==ix
                assert all(record[k]==original[k] for k in ("room_dim","rt60","distance"))
                scene["cues"]=torch.stack([ds_train._get_azim_vector(a) for a in angles])
                record["angles"]=angles
            if i==0 and j==0:
                repeat,repeated=render(ds_train,renderer,train[ix],draw["dry"],angles,seed)
                if new_directions:
                    repeated["angles"]=angles
                assert record==repeated and torch.equal(scene["images"],repeat["images"])
                assert not torch.equal(scene["images"][:2],train[ix]["images"][:2])
                s.dump(folder/"first-room.json",dict(seed=seed,angles=angles,room=record,
                    reference_mic_rms=[float(v[0].double().square().mean().sqrt()) for v in scene["images"][:2]],
                    original_mic_rms=[float(v[0].double().square().mean().sqrt()) for v in train[ix]["images"][:2]],
                    images=[s.tensor_hash(v) for v in scene["images"][:2]]))
            scene["enrollments"]=enroll
            draws.append(dict(seed=seed,cue_scene=ix,**record))
            for target in ((i+2*j)%2,(i+2*j+1)%2):
                item,_=f.batch(scene,target,prior["level"],False,False)
                batch.append(item)
        step=3096+i
        torch.manual_seed(81000+step)
        torch.cuda.manual_seed_all(81000+step)
        assert {int(v["step"]) for v in opt.state.values()}=={step}
        result=f.train.train_epoch_accumulated(model,torch.device("cuda"),opt,batch,None,None,
            scaler=scaler,accumulation_steps=8,use_amp=True,amp_dtype=torch.float16,is_main_process=False,
            grad_clip_norm=cfg["grad_clip_norm"],fail_on_nonfinite=True,skip_nonfinite_gradients=False)
        torch.cuda.synchronize()
        assert np.isfinite(result["loss"]) and {int(v["step"]) for v in opt.state.values()}=={step+1}
        s.save_pt(ck,dict(binding=binding,global_step=step+1,model=model.state_dict(),optimizer=opt.state_dict(),
            scheduler=sched.state_dict(),scaler=scaler.state_dict(),cpu_rng=torch.get_rng_state(),
            gpu_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),room_draws=draws))
        s.dump(folder/"progress.json",dict(updates=i+1,adam=step+1,latest_rooms=draws[-4:],checkpoint=str(ck),
                                          checkpoint_sha256=s.sha(ck),training_loss=result["loss"]))
        if i+1 in (128,304):
            evaluate(i+1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--new-directions",action="store_true")
    run(parser.parse_args().new_directions)
