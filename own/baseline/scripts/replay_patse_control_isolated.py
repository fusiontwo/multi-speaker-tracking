"""Decode one registered steering-control waveform per CPU process before scoring all 24."""
import argparse
from pathlib import Path
import subprocess
import sys
import time

from scripts import replay_patse_steering_control as design


def items(work, controlled):
    scenes, _, _, _ = design.roster()
    for name, slot, _, arm, _, wave, _ in design.streams(scenes, controlled):
        if arm.startswith("selected_"):
            yield (arm,name,slot),wave,work/arm/name/(slot+".json")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("controlled",type=Path)
    p.add_argument("--one",nargs=3,metavar=("ARM","SCENE","SLOT"))
    a=p.parse_args()
    rows=list(items(a.work,a.controlled))
    if len(rows)!=24 or len({key for key,_,_ in rows})!=24:
        raise ValueError("Expected 12 geometry and 12 empirical predictions")
    if a.one:
        from baselines.patse.transcribe import TargetTranscriber, WHISPER_FILES
        _,wave,receipt=next(r for r in rows if r[0]==tuple(a.one))
        if receipt.exists():
            raise FileExistsError(receipt)
        checkpoint=design.sha(design.WHISPER/"model.bin")
        config=design.sha(design.ASR_CONFIG)
        if checkpoint!=WHISPER_FILES["model.bin"] or config!=design.read(design.EMPIRICAL/"inference_protocol.json")["whisper_config_sha256"]:
            raise ValueError("Different recognizer weights or configuration")
        result=TargetTranscriber(design.WHISPER,device="cpu").recognize(wave)
        result.update(checkpoint_sha256=checkpoint,config_sha256=config,device="cpu",compute_type="float32")
        receipt.parent.mkdir(parents=True,exist_ok=True)
        design.save(receipt,result)
        print(a.one,flush=True)
        return
    for key,_,receipt in rows:
        if receipt.exists():
            continue
        command=["bash","scripts/run_rebuild_guarded.sh",sys.executable,"-u","-m",
                 "scripts.replay_patse_control_isolated",str(a.work),str(a.controlled),"--one",*key]
        while True:
            rc=subprocess.run(command).returncode
            if rc!=75: break
            time.sleep(45)
        if rc: raise subprocess.CalledProcessError(rc,command)
    design.compare(a.work,a.controlled)


if __name__=="__main__":
    main()
