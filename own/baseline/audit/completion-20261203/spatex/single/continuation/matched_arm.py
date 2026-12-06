"""Run one registered training or scoring stage with the native optimizer and cached evidence."""
import argparse
import hashlib
import importlib.util
import os
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import run as study


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--arm",choices=["original","radial"],required=True)
    parser.add_argument("--phase",choices=["train","evaluate","verify"],required=True)
    args=parser.parse_args()
    arm=args.arm
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    base=study.training_route.prepare()
    data_file=base/study.training_route.DATA
    spec=importlib.util.spec_from_file_location("bounded_radial_dataset",data_file)
    radial=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(radial)
    study.overlay.apply_block_checkpointing()
    c=study.c
    cfg=c.read(c.CFG)
    assert c.sha(study.PARENT)==study.PARENT_SHA
    files=[HERE/"registration.md",Path(study.__file__),c.CFG,data_file,
           Path(study.check.dataset.__file__),Path(study.check.network_TACDeFTAN2.__file__)]
    binding=hashlib.sha256(repr([study.PARENT_SHA,c.RELEASE,*map(c.sha,files)]).encode()).hexdigest()
    pop=c.read(study.OUT/"population.json")
    assert pop["binding"]==binding and len(pop["rows"])==study.N
    historical=study.OUT/"historical-inputs.json"
    fresh=study.OUT/"fresh-inputs.json"
    assert historical.is_file() and fresh.is_file()
    if args.phase == "verify":
        print("Verified original training code, fixed renderer, parent checkpoint and both sealed rosters")
        return
    if args.phase=="evaluate":
        progress=c.read(study.OUT/arm/"progress.json")
        assert len(progress)==study.N//study.ACC and progress[-1]["global_step"]==758
    provider=radial if arm=="radial" else study.check.dataset
    model=study.run_training(arm,provider,cfg,pop["rows"],binding)
    if args.phase=="train":
        return
    weight_hash=c.sha(study.OUT/arm/"resume.pt")
    results={}
    for split,module,key,seed,manifest in [
        ("historical",study.check.dataset,"train_data",230,historical),
        ("fresh",radial,"val_data",study.FRESH_SEED,fresh),
    ]:
        sampler=study.dataset(module,cfg,key,seed,0)
        scenes=[c.render(sampler,i) for i in range(16)]
        expected=c.read(manifest)
        assert expected==dict(offset=1,rows=[dict(i=i,**c.record(scene)) for i,scene in enumerate(scenes)])
        folder=study.OUT/arm/split
        folder.mkdir(parents=True,exist_ok=True)
        results[split]=study.evaluate(model,scenes,expected,folder,binding+weight_hash)
    c.dump(study.OUT/(arm+"-scores.json"),results)
    assert not torch.cuda.is_initialized()

if __name__=="__main__":
    main()
