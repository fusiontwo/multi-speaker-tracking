"""Run a bounded turn of the native SpatialNet optimizer and retain its committed training state."""
import argparse
import json
import os
from pathlib import Path
import signal
import sys
import threading

from common.file_hash import sha256_file


def inherit_validated_epochs(work):
    """Find verified prior epoch weights when the optimizer moved between source-transport runs."""
    child = work
    visited = {work.resolve()}
    linked = []
    while True:
        origin = json.loads((child/"protocol.json").read_text()).get("restored_from")
        if not origin:
            return linked
        parent = Path(origin["path"])
        if parent.resolve() in visited or sha256_file(parent/"protocol.json") != origin["parent_protocol"]:
            raise ValueError("Changed or cyclic SpatialNet parent protocol")
        visited.add(parent.resolve())
        for receipt in sorted(parent.glob("epoch_*.json")):
            info = json.loads(receipt.read_text())
            weights = parent / ("epoch_%03d.pt" % info["epoch"])
            if sha256_file(weights) != info["checkpoint_sha256"]:
                raise ValueError("Changed parent epoch weights")
            target = work / weights.name
            if target.exists():
                if sha256_file(target) != info["checkpoint_sha256"]:
                    raise ValueError("Conflicting epochs in registered training history")
            else:
                os.link(weights,target)
                linked.append(dict(epoch=info["epoch"],sha256=info["checkpoint_sha256"],source=str(weights)))
        child = parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--minutes",type=float,default=8)
    parser.add_argument("--initialize-from", type=Path, help="Verified native optimizer for a new continuation directory")
    parser.add_argument("--size", choices=("small", "large"), default="small")
    args=parser.parse_args()
    if args.minutes <= 0:
        raise ValueError("Use a positive duration")
    established = (args.work/"protocol.json").is_file()
    if established:
        original=json.loads((args.work/"protocol.json").read_text())
        prior=Path(original["restored_from"]["path"])
        if args.initialize_from and args.initialize_from.resolve() != prior.resolve():
            raise ValueError("Optimizer parent differs from the registered continuation")
        print("Inherited validated epoch checkpoints",inherit_validated_epochs(args.work),flush=True)
    elif args.initialize_from:
        prior=args.initialize_from
    else:
        parser.error("A new continuation requires --initialize-from")
    from scripts.capped_torch import configure
    configure()
    from baselines.spatialnet import train_streaming
    done=threading.Event()
    def stop_after_turn():
        # Install the time limit only once the native trainer can durably save on SIGTERM.
        while signal.getsignal(signal.SIGTERM) in (signal.SIG_DFL,signal.SIG_IGN,None):
            if done.wait(1):
                return
        if not done.wait(args.minutes*60):
            os.kill(os.getpid(),signal.SIGTERM)
    timer=threading.Thread(target=stop_after_turn,daemon=True)
    timer.start()
    sys.argv=["train_streaming","--assets","configs/spatialnet_recovered_original.json",
              "--output",str(args.work),"--size",args.size,"--continue-from",str(prior)]
    if established:
        sys.argv.append("--resume")
    try:
        train_streaming.main()
    finally:
        done.set()


if __name__=="__main__":
    main()
