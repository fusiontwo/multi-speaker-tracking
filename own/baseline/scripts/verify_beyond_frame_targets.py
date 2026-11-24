"""Replay training labels against saved frame-level hashes and the original comparison on long meetings."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import torch

from baselines.beyond_der.data import targets
from evaluation.io import digest, read_jsonl


def original_targets(turns, frames, offset):
    centres = (torch.arange(frames) + .5) * .01 + offset
    speakers = sorted({str(u["speaker"]) for u in turns
                       if u["end"] > offset and u["start"] < offset + frames * .01})
    y = torch.zeros(frames, len(speakers))
    for turn in turns:
        s = str(turn["speaker"])
        if s in speakers:
            y[(centres >= turn["start"]) & (centres < turn["end"]), speakers.index(s)] = 1
    keep = y.any(dim=0)
    return y[:, keep], [s for s, k in zip(speakers, keep) if k]


def verify(manifest, previous):
    rows = read_jsonl(manifest)
    sessions = {(r["dataset"], r["session"]): r for r in rows}
    frozen = json.loads(previous.read_text())
    registered = [(r["dataset"], r["session"]) for r in frozen]
    if set(registered) != sessions.keys() or len(registered) != len(rows):
        raise ValueError("The prespecified manifest and original training evidence differ")
    longest = {max((k for k in sessions if k[0] == corpus), key=lambda k: len(sessions[k]["utterances"]))
               for corpus in {k[0] for k in sessions}}
    proof = []
    for key, ref in zip(registered, frozen):
        turns = sessions[key]["utterances"]
        start = time.monotonic()
        y, s = targets(turns, ref["frames"], ref["start"])
        seconds = time.monotonic() - start
        label_hash = hashlib.sha256(y.numpy().tobytes()).hexdigest()
        if s != ref["speakers"] or label_hash != ref["labels_sha256"]:
            raise ValueError(f"Changed training supervision for {key}")
        row = dict(dataset=key[0], session=key[1], frames=ref["frames"], turns=len(turns),
                   labels_sha256=label_hash, speakers=s, seconds=seconds)
        if key in longest:
            start = time.monotonic()
            old, old_s = original_targets(turns, ref["frames"], ref["start"])
            row["original_seconds"] = time.monotonic() - start
            if old_s != s or not torch.equal(y, old):
                raise ValueError(f"Original full-frame comparisons disagree for {key}")
        proof.append(row)
    return dict(manifest_sha256=digest(manifest), original_hashes_sha256=digest(previous),
                sessions=len(proof), frames=sum(r["frames"] for r in proof), records=proof)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest","previous","output"):
        parser.add_argument(arg,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = verify(args.manifest, args.previous)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result["sessions"], result["frames"], flush=True)
