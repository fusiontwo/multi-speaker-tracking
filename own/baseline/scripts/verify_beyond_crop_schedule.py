"""Verify single-rank crop draws, active speakers and optimizer steps for a completed pretraining run."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluation.io import digest, read_jsonl


def read(path):
    return json.loads(path.read_text())


def check(corpus, run):
    proof = read(run/"completion.json")
    cfg = read(run/"protocol.json")
    history = read_jsonl(run/"steps.jsonl")
    scenes = read_jsonl(corpus/"scenes.jsonl")
    files = {"checkpoint": run/"latest.pt", "schedule": run/"steps.jsonl", "protocol": run/"protocol.json",
             "corpus": corpus/"scenes.jsonl", "corpus_receipt": corpus/"complete.json"}
    hashes = {k:digest(v) for k,v in files.items()}
    if (cfg["world"] != 1 or cfg["features"]["snip_edges"] or cfg["features"]["frame_shift"] != 10 or
            cfg["features"]["sample_rate"] != 16000 or hashes["corpus"] != cfg["source"] or
            hashes["checkpoint"] != proof["checkpoint_sha256"] or hashes["protocol"] != proof["protocol_sha256"] or
            len(history) != cfg["steps"] or len(scenes) != proof["source_corpus_recordings"]):
        raise ValueError("Different source, checkpoint, frame clock or run length")
    spans = {}
    for s in scenes:
        folder = corpus/s["scene"]
        annotation = folder/"source_segments.jsonl"
        if digest(annotation) != s["source_segments_sha256"] or digest(folder/(s["scene"]+".wav")) != s["wav_sha256"]:
            raise ValueError(f"Changed data for {s['scene']}")
        spans[s["scene"]] = read_jsonl(annotation)
    use, count, by_scene = Counter(), Counter(), Counter()
    for step, row in enumerate(history, 1):
        if row["step"] != step or not all(math.isfinite(row[k]) for k in ("loss","gradient_norm","lr")):
            raise ValueError("Incomplete or invalid optimizer history")
        rng = np.random.default_rng(np.random.SeedSequence([cfg["seed"],step,0]))
        rng.integers(2**31)  # native trainer's dropout seed
        picks = rng.integers(len(scenes),size=cfg["global_batch"])
        for idx, item in zip(picks,row["rank0_draws"],strict=True):
            s = scenes[idx]
            start = int(rng.integers(max(1,s["samples"]-220*16000+1)))
            frames = (min(s["samples"]-start,220*16000)+80)//160
            if (s["scene"],start,frames) != (item["scene"],item["start_sample"],item["frames"]):
                raise ValueError(f"Scene or crop changed at step {step}")
            # Search each interval against the float32 frame centres used by the native supervision.
            centres = (np.arange(frames,dtype=np.float32)+.5)*np.float32(.01)+np.float32(start/16000)
            active = set()
            for span in spans[s["scene"]]:
                lo = np.searchsorted(centres,np.float32(span["render_start"]/16000))
                hi = np.searchsorted(centres,np.float32(span["render_end"]/16000))
                if lo < hi:
                    active.add(span["speaker"])
            if sorted(active) != item["speakers"]:
                raise ValueError(f"Different active speaker identities at step {step}")
            use[s["scene"]] += 1
            count[len(active)] += 1
            by_scene[f"{s['speakers']}->{len(active)}"] += 1
    state = torch.load(run/"latest.pt",map_location="cpu",weights_only=True,mmap=True)
    adam = state["optimizer_state"]["state"]
    if (not adam or {int(v["step"]) for v in adam.values()} != {len(history)} or
            state["training_steps"] != len(history) or state["protocol_sha256"] != hashes["protocol"]):
        raise ValueError("Final optimizer step mismatch")
    return dict(hashes=hashes, history_steps=len(history), checked_training_crops=sum(count.values()),
                scenes_used=len(use), scene_draws=use, active_speaker_histogram=count, nominal_to_active=by_scene,
                optimizer_states=len(adam), first_loss=history[0]["loss"], last_loss=history[-1]["loss"],
                scope="Whole local run. No evaluation audio, test labels or threshold selection.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("corpus","run","output"):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    result = check(a.corpus,a.run)
    with a.output.open("x") as stream:
        json.dump(result,stream,indent=2)
        stream.write("\n")
    print(json.dumps({k:result[k] for k in ("history_steps","checked_training_crops","scenes_used","active_speaker_histogram","optimizer_states")}))
