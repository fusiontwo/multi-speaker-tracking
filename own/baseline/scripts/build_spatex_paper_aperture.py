"""Regenerate the SPATEX unseen arrays with the paper's maximum-pairwise-distance aperture."""
import argparse
from collections import Counter
from copy import copy
import json
from pathlib import Path
import random
import sys
from unittest.mock import patch

import torch

from common.file_hash import sha256_file
from scripts import replay_spatex_extrapolation as replay


def paper_array(native, dataset, rng, generator):
    state = rng.getstate()
    torch_state = generator.get_state()
    n, geometry, original = native(dataset, rng, generator)
    dataset.aperture_measurement = None
    if geometry != "random":
        return n, geometry, original
    # Recover the very same draw, measurement perturbation and position RNG state.
    probe = random.Random()
    probe.setstate(state)
    if dataset.variable_n_mics or probe.choice(dataset._geometry_pool()) != "random":
        raise ValueError("Expected the native fixed-count random geometry draw")
    nominal = probe.uniform(*dataset.random_aperture_range)
    if probe.getstate() != rng.getstate():
        raise ValueError("The native geometry consumed different random draws")
    nominal_dataset = copy(dataset)
    nominal_dataset.sensor_position_error_std = 0
    probe.setstate(state)
    replay_rng = torch.Generator().set_state(torch_state)
    _, _, clean = native(nominal_dataset, probe, replay_rng)
    jitter = torch.randn(clean.shape, dtype=clean.dtype, generator=replay_rng)*dataset.sensor_position_error_std
    if not torch.equal(original, clean+jitter) or not torch.equal(generator.get_state(),replay_rng.get_state()):
        raise ValueError("The nominal coordinates or position noise differ from the author implementation")
    diameter = torch.pdist(clean).max().item()
    adjusted = clean*(nominal/diameter)
    if abs(torch.pdist(adjusted).max().item()-nominal) > 1e-6:
        raise ValueError("Failed to impose the paper aperture before position error")
    dataset.aperture_measurement = dict(drawn_m=nominal, native_before_noise_m=diameter,
                                        corrected_before_noise_m=torch.pdist(adjusted).max().item(),
                                        original_mic_xyz=original.tolist())
    return n, geometry, adjusted+jitter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "speech", "original_audio", "original_scores", "audio", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--channels", type=int, choices=(9,10), required=True)
    args = parser.parse_args()
    if args.original_audio.resolve() == args.audio.resolve() or args.original_scores.resolve() == args.out.resolve():
        parser.error("Separate the corrected recordings and receipts from the released-generator run")
    sys.path.insert(0, str(args.source.resolve()))
    from src.training.dataset import LibriSpeechTSEDataset

    n = args.channels
    group = f"unmatched_{n}mic"
    original_manifest = args.original_scores/(group+"_inputs.json")
    original = json.loads(original_manifest.read_text())
    source_module = sys.modules[LibriSpeechTSEDataset.__module__].__file__
    policy = dict(original_inputs=sha256_file(original_manifest), implementation=sha256_file(__file__),
                  source_dataset=sha256_file(source_module), geometry="maximum pair distance before native 1 cm jitter")
    args.out.mkdir(exist_ok=True, parents=True)
    args.audio.mkdir(exist_ok=True, parents=True)
    registration = args.audio/(group+"_protocol.json")
    if registration.exists():
        if json.loads(registration.read_text()) != policy:
            raise ValueError("Different aperture registration")
    else:
        if (args.audio/"seg_2s"/group).exists():
            raise ValueError("Unregistered generated recordings")
        with registration.open("x") as stream:
            json.dump(policy, stream, indent=2)
    native = LibriSpeechTSEDataset._sample_array
    get = LibriSpeechTSEDataset.__getitem__

    def sampled(dataset, rng, torch_generator=None):
        return paper_array(native, dataset, rng, torch_generator)

    def item(dataset, index):
        sample = get(dataset, index)
        if dataset.aperture_measurement is not None:
            sample["metadata"]["aperture_measurement"] = dataset.aperture_measurement
        return sample

    arguments = ["spatex", "build", str(args.source), str(args.speech), str(args.audio), str(args.out),
                 "--channels", str(n), "--geometry", "unmatched"]
    with (patch.object(LibriSpeechTSEDataset, "_sample_array", sampled),
          patch.object(LibriSpeechTSEDataset, "__getitem__", item), patch.object(sys,"argv",arguments)):
        replay.main()
    corrected = json.loads((args.out/(group+"_inputs.json")).read_text())
    categories = Counter()
    outside = 0
    changes = Counter()
    for index,(old,new) in enumerate(zip(original["inputs"],corrected["inputs"],strict=True)):
        before_path = replay.scene_files(args.original_audio/"seg_2s"/group,index)["meta"]
        after_path = replay.scene_files(args.audio/"seg_2s"/group,index)["meta"]
        if sha256_file(before_path)!=old["meta"] or sha256_file(after_path)!=new["meta"]:
            raise ValueError(f"Metadata hash mismatch in scene {index}")
        before, after = [json.loads(p.read_text()) for p in (before_path,after_path)]
        geometry = before["geometry_type"]
        categories[geometry] += 1
        if geometry == "random":
            trace = after.pop("aperture_measurement")
            if before.pop("mic_xyz") != trace["original_mic_xyz"]:
                raise ValueError(f"Different original random positions in scene {index}")
            after.pop("mic_xyz")
            outside += not 0.05 <= trace["native_before_noise_m"] <= 0.25
        if before != after or old["enrollment"] != new["enrollment"]:
            raise ValueError(f"A non-geometry draw changed in scene {index}")
        if old["mixture"] != new["mixture"]:
            changes[geometry] += 1
        if geometry != "random" and old != new:
            raise ValueError(f"The unchanged {geometry} acoustics differ in scene {index}")
    receipt = dict(protocol=policy, count=sum(categories.values()), geometries=categories,
                   old_random_nominal_outside_paper_range=outside, changed_mixtures=changes,
                   corrected_inputs=sha256_file(args.out/(group+"_inputs.json")))
    with (args.out/(group+"_paired.json")).open("x") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
