"""Resume the verified room-order optimizer without changing historical PATSE snapshots."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
from unittest.mock import patch

import torch

from baselines.patse import train_dialogues as training
from baselines.patse.training import source_hashes
from evaluation.io import digest
from experiments.patse_recovered_training import PARITY, OUT as ORIGINAL, SceneAudio


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("evidence",type=Path)
    p.add_argument("--rooms",type=int,default=10)
    a = p.parse_args()
    if a.rooms < 1 or a.output.resolve() == ORIGINAL.resolve():
        p.error("Use a new optimizer directory and a positive room block size")
    a.output.mkdir(parents=True,exist_ok=True)
    a.evidence.mkdir(parents=True,exist_ok=True)
    initial = ORIGINAL/"milestone_71.pt"
    stamp = json.loads((ORIGINAL/"milestone_71.json").read_text())
    original_protocol = ORIGINAL/"protocol.json"
    if (digest(initial), digest(original_protocol), digest(PARITY)) != (stamp["checkpoint_sha256"], stamp["native_protocol"], stamp["parity"]):
        raise ValueError("Original optimizer or training inputs changed")
    plan = json.loads(original_protocol.read_text())
    previous = plan["source_sha256"]
    optional_pool = str(Path(training.__file__).with_name("deterministic_pool.py"))
    def registered_hashes():
        current = source_hashes()
        # The separate full-dialogue experiment can install this operator. The
        # room-order optimizer predates it and must continue with native TIGER.
        if optional_pool not in previous and optional_pool in current:
            if "baselines.patse.deterministic_pool" in sys.modules:
                raise ValueError("An unregistered pooling implementation is active")
            current.pop(optional_pool)
        return current
    current = registered_hashes()
    differences = {f: [previous.get(f), current.get(f)] for f in sorted(previous.keys() | current.keys())
                   if previous.get(f)!=current.get(f)}
    # The historical lock covered every Python file in the package, including inference tools.
    # The trainer, objective, TIGER backbone, optimizer and renderer must match the saved run.
    downstream = {"export_room_checkpoint.py","prepare_validation_audio.py","supervised_inference.py","transcribe.py"}
    if any(Path(f).name not in downstream or Path(f).parent.name!="patse" for f in differences):
        raise ValueError(f"Training implementation changed: {list(differences)}")
    plan["source_sha256"] = current
    protocol = a.output/"protocol.json"
    if not protocol.exists():
        protocol.write_text(json.dumps(plan,indent=2)+"\n")
    if json.loads(protocol.read_text())!=plan:
        raise ValueError("Prior continuation configuration differs")
    receipt = dict(parent_sha256=digest(initial), original_protocol_sha256=digest(original_protocol),
                   current_protocol_sha256=digest(protocol), different_downstream_files=differences,
                   case_renderer=digest("experiments/patse_recovered_training.py"), waveform_parity_sha256=digest(PARITY))
    lock = a.evidence/"continuation.json"
    if lock.exists() and json.loads(lock.read_text())!=receipt:
        raise ValueError("Existing optimizer does not share the registered experiment")
    lock.write_text(json.dumps(receipt,indent=2)+"\n")
    latest = a.output/"latest.pt"
    if not latest.exists():
        os.link(initial,latest)
    state = torch.load(latest,map_location="cpu",weights_only=True)
    before = len(state["rooms"])
    if not state["optimizer"]["state"] or not 71 <= before <= 3360:
        raise ValueError("Invalid original optimizer state")
    del state
    count = before
    stop = min(before+a.rooms,3360)
    verified = SceneAudio()
    def render(scene, commit, noise):
        nonlocal count
        result = verified.render(scene,commit,noise)
        count += 1
        if count == stop and stop < 3360:
            os.kill(os.getpid(),signal.SIGTERM)
        return result
    arguments = ["train_dialogues","--output",str(a.output),"--epochs","1","--resume"]
    with patch.object(sys,"argv",arguments), patch.object(training,"render",render), patch.object(training,"source_hashes",registered_hashes):
        training.main()
    if registered_hashes()!=current:
        raise ValueError("PATSE training implementation changed during optimization")
    history = json.loads((a.output/"room_history.json").read_text())
    if len(history)!=stop or count!=stop:
        raise ValueError("Incomplete optimizer block")
    checkpoint = dict(start_rooms=before, end_rooms=stop, state_sha256=digest(latest),
                      protocol_sha256=digest(protocol), train_updates=sum(x["windows"] for x in history if x["split"]=="train"),
                      source_reads=verified.audio.read_counts, new_rooms=history[before:], completed_pass=(a.output/"completion.json").exists())
    (a.evidence/f"rooms_{stop:04d}.json").write_text(json.dumps(checkpoint,indent=2)+"\n")
    print(stop,checkpoint["train_updates"],checkpoint["state_sha256"],flush=True)


if __name__ == "__main__":
    main()
