"""Recover the first fine-tuning epoch's exact speaker-count targets from its final random state."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import torch

from baselines.beyond_der.data import chunk_shuffle, targets
from evaluation.io import digest, iter_jsonl


def fingerprint(tensor):
    return hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()


def check(folder, manifest, dev_score):
    run = torch.load(folder/"latest.pt", map_location="cpu", weights_only=True, mmap=True)
    provenance = run["training_provenance"]
    settings = run["training_settings"]
    dev = json.loads(dev_score.read_text())
    if (run["epoch"] != 1 or run["model_config"]["attractor"] != "ta"
            or digest(manifest) != provenance["manifest_sha256"]
            or dev["epoch"] != 1 or dev["updates"] != run["training_steps"]):
        raise ValueError("Requires the registered first epoch of the Transformer attractor")
    for name, expected in dev["files_sha256"].items():
        if digest(folder/name) != expected:
            raise ValueError(f"Development measurements are from a different run: {name}")
    recordings = [r for r in iter_jsonl(manifest) if r["dataset"] in provenance["datasets"] and r["split"] == "train"]
    evidence = [r for r in json.loads((folder/"feature_evidence.json").read_text()) if r["split"] == "train"]
    if [(r["dataset"], r["session"]) for r in recordings] != [(r["dataset"], r["session"]) for r in evidence]:
        raise ValueError("Training feature inventory and manifest order differ")
    generator = torch.Generator().manual_seed(provenance["seed"])
    order = torch.randperm(len(recordings), generator=generator).tolist()
    shift = run["feature_config"]["frame_shift"]
    crop = round(settings["crop_seconds"]*1000/shift)
    rows = []
    for index in order:
        r, registered = recordings[index], evidence[index]
        y, people = targets(r["utterances"], registered["frames"], registered["start"], shift/1000)
        if people != registered["speakers"] or fingerprint(y) != registered["labels_sha256"]:
            raise ValueError(f"Changed training labels for {r['session']}")
        # Supply frame indices in place of features. The sampler acts only on the time axis.
        samples, labels = chunk_shuffle(torch.arange(len(y)), y, generator,
                                        settings["chunk_frames"], settings["shuffle_probability"])
        offset = int(torch.randint(len(y)-crop+1, (), generator=generator)) if len(y) > crop else 0
        frames = samples[offset:offset+crop]
        labels = labels[offset:offset+crop]
        active = labels.any(0).tolist()
        rows.append(dict(dataset=r["dataset"], session=r["session"], whole=len(people),
                         crop=sum(active), frame_count=len(frames), original_frame_indices_sha256=fingerprint(frames),
                         surviving_speakers=[p for p, keep in zip(people,active,strict=True) if keep]))
    state = generator.get_state()
    if not torch.equal(state, run["generator_state"]):
        raise ValueError("Speaker target replay did not reach the saved optimizer checkpoint's RNG state")
    count = Counter(r["crop"] for r in rows)
    return dict(sessions=len(rows), actual_updates=run["training_steps"], crop_seconds=settings["crop_seconds"],
                full_recording_count_histogram=Counter(r["whole"] for r in rows), crop_count_histogram=count,
                recordings_losing_speakers=sum(r["whole"] != r["crop"] for r in rows),
                positives_per_existence_slot=[sum(n for k,n in count.items() if k >= i) for i in range(1,10)],
                dev_estimates=dev["all_domains"]["estimated_counts"],
                generator_state_sha256=fingerprint(state), checkpoint_sha256=digest(folder/"latest.pt"),
                source_manifest_sha256=digest(manifest), development_score_sha256=digest(dev_score), training=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("training", "manifest", "development", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = check(args.training, args.manifest, args.development)
    with args.output.open("x") as output:
        json.dump(result, output, indent=2)
        output.write("\n")
