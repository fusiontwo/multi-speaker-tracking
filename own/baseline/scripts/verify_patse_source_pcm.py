"""Check the registered timings and whole decoded speech across PATSE data splits."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
from io import TextIOWrapper
from itertools import combinations
import json
from pathlib import Path

import soundfile as sf

from common.file_hash import sha256_file
from scripts.replay_patse_corpus import DATA
from scripts.restore_patse_training_speech import PLAN


def original_inputs(source):
    if sha256_file(PLAN) != source["plan_sha256"] or source["native_loader_reads"]["verified_local"] != 20024:
        raise ValueError("A completed native speech input verification is required")
    inputs = {}
    for line in PLAN.open():
        scene = json.loads(line)
        for speaker in scene["speakers"]:
            for event in speaker["events"]:
                start = event["start_sample"]
                used = event["used_samples"]
                if not (0 <= start < 960000 and 0 < used <= min(event["samples"], 960000-start)):
                    raise ValueError(f"Training event exceeds the registered waveform: {event}")
                path = event["path"]
                row = (scene["split"], event["samples"], event["sha256"])
                if inputs.setdefault(path, row) != row:
                    raise ValueError(f"Inconsistent speech event for {path}")
    for relative, digest in source["original_test_clean_sources"].items():
        inputs[str(DATA/relative)] = ("test", None, digest)
    if Counter(row[0] for row in inputs.values()) != {"train": 17950, "dev": 2074, "test": 285}:
        raise ValueError("Incomplete clean speech input registration")
    return inputs


def decode(item):
    path, (split, expected_samples, digest) = item
    if sha256_file(path) != digest:
        raise ValueError(f"Container bytes changed for {path}")
    with sf.SoundFile(path) as audio:
        if (audio.samplerate, audio.channels, audio.subtype) != (16000, 1, "PCM_16"):
            raise ValueError(f"Unexpected native PCM encoding in {path}")
        samples = audio.read(dtype="int16").astype("<i2", copy=False)
        if len(samples) != audio.frames or (expected_samples is not None and len(samples) != expected_samples):
            raise ValueError(f"Native sample count differs from the training plan for {path}")
        return split, path, len(samples), digest, hashlib.sha256(samples.tobytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("speech_receipt", type=Path)
    parser.add_argument("per_file", type=Path)
    parser.add_argument("summary", type=Path)
    args = parser.parse_args()
    if args.per_file.exists() or args.summary.exists():
        raise FileExistsError("Use new receipt paths")
    inputs = original_inputs(json.loads(args.speech_receipt.read_text()))
    hashes = defaultdict(set)
    frames = Counter()
    rows = Counter()
    # Identical native inputs give the same compressed inventory across output paths and dates.
    with (ThreadPoolExecutor(3) as pool, args.per_file.open("xb") as raw,
          gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as compressed,
          TextIOWrapper(compressed, encoding="utf-8", newline="") as stream):
        writer = csv.writer(stream)
        writer.writerow(("split", "source", "samples", "container_sha256", "pcm_s16le_sha256"))
        for row in pool.map(decode, sorted(inputs.items())):
            split, _, count, _, pcm = row
            writer.writerow(row)
            hashes[split].add(pcm)
            frames[split] += count
            rows[split] += 1
    overlap = {f"{a}/{b}":sorted(hashes[a] & hashes[b]) for a, b in combinations(sorted(hashes), 2)}
    result = dict(verified_files=rows, native_samples=frames, shared_whole_pcm=overlap,
                  unique_whole_pcm={split:len(digests) for split, digests in hashes.items()},
                  native_loader_receipt_sha256=sha256_file(args.speech_receipt), plan_sha256=sha256_file(PLAN),
                  per_file_sha256=sha256_file(args.per_file), libsndfile=sf.__libsndfile_version__,
                  scope="Whole clean mono recordings with identical decoded PCM. The test clean tracks contain assembled dialogue. Shared excerpts and external pretraining membership are outside this comparison.")
    with args.summary.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
