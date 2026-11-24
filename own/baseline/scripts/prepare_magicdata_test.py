"""Run the publisher's split/RTTM generator and verify the audio in its selected partitions."""
import argparse
from contextlib import chdir
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile
from unittest.mock import patch

import requests
import soundfile as sf

from evaluation.io import digest, write_jsonl
from scripts.acquire_magicdata_ramc import ARCHIVE_SHA256

REV = "3f945d23f3707fd2a7972f6730ebc5053d5f15bb"
SCRIPT = f"https://raw.githubusercontent.com/MagicHub-io/MagicData-RAMC/{REV}/sd/scripts/prepare_magicdata_180h.py"
SCRIPT_SHA = "ba07aa0ee4f2cf42cb2861552a1148626c6ef0c15dc79c0e33d1a283bf935292"
SPLIT_SHA = {
    "train": "35229a41269461db9c586c6317f9a87916423b31d7e6a763e43315221f0035c1",
    "dev": "a3298b7efcf04b1cd57a4827c20eb15de45f5e9b7b6764dd391ab52145f9ab22",
    "test": "192b11c131b04feadf2e75e2190f4c157875b9285bd50ef55041fa9d20c68b33",
}


def verify_publisher_rosters(work, splits, downloaded=None):
    for subset, expected in SPLIT_SHA.items():
        name = subset + ".tsv"
        local = work / name
        if not local.is_file():
            if downloaded and (downloaded / name).is_file():
                data = (downloaded / name).read_bytes()
            else:
                url = f"https://raw.githubusercontent.com/MagicHub-io/MagicData-RAMC/{REV}/tsv/{name}"
                response = requests.get(url, timeout=30)
                response.raise_for_status()
                data = response.content
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"Unexpected publisher split file: {name}")
            local.write_bytes(data)
        if digest(local) != expected or splits[subset] != [Path(line).stem for line in local.read_text().splitlines()]:
            raise ValueError(f"Generated IDs or order differ from publisher {name}")


def write_partition_manifest(ids, waves, rttm, manifest, split):
    annotations = {sid:[] for sid in ids}
    for line in rttm.read_text().splitlines():
        _, sid, _, start, duration, _, _, speaker, *_ = line.split()
        annotations[sid].append(dict(speaker=speaker, start=float(start), end=float(start)+float(duration)))
    rows = []
    for sid in ids:
        wave = waves[sid]
        if not annotations[sid]:
            raise ValueError("Empty publisher RTTM")
        rows.append(dict(dataset="magicdata-ramc", session=sid, split=split, uem=[[0.,wave["seconds"]]],
                         leakage_group="magicdata-ramc:"+sid, utterances=annotations[sid],
                         recordings=[dict(recording="original", channels=wave["channels"],
                                          audio_paths=[wave["path"]], duration=wave["seconds"])]))
    write_jsonl(manifest, rows)


def write_test_manifest(ids, waves, rttm, manifest):
    write_partition_manifest(ids, waves, rttm, manifest, "test")


def lossless_training_wave(original, target):
    """Store training PCM once and verify its decoded int16 identity before publishing."""
    import numpy as np

    with sf.SoundFile(original) as source:
        if (source.subtype, source.samplerate, source.channels) != ("PCM_16", 16000, 1):
            raise ValueError(f"Unexpected publisher waveform: {original}")
        temporary = target.with_suffix(".partial")
        dest = target if target.exists() else temporary
        if dest == temporary:
            with sf.SoundFile(dest, "w", 16000, 1, format="FLAC", subtype="PCM_16") as stream:
                for block in source.blocks(blocksize=131072, dtype="int16"):
                    stream.write(block)
            source.seek(0)
        output_hash = hashlib.sha256()
        with sf.SoundFile(dest) as restored:
            if (restored.samplerate, restored.channels, len(restored)) != (16000, 1, len(source)):
                raise ValueError(f"Changed recording clock in {target}")
            for block in source.blocks(blocksize=131072, dtype="int16"):
                if not np.array_equal(block, restored.read(len(block), dtype="int16")):
                    raise ValueError(f"Different decoded samples in {target}")
                output_hash.update(block.astype("<i2",copy=False).tobytes())
        if dest == temporary:
            temporary.replace(target)
    return output_hash.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("acquisition", type=Path)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--train-dev", type=Path, help="Also retain the 308 training and development waves losslessly as FLAC")
    parser.add_argument("--test-wavs", type=Path, help="Verify and reuse an existing publisher test WAV directory")
    args = parser.parse_args()
    root = args.root.resolve()
    archive = root / "MagicData-RAMC.tar.gz"
    acquisition = json.loads(args.acquisition.read_text())
    if not acquisition["gzip_crc_verified"] or digest(archive) != acquisition["archive_sha256"] or acquisition["archive_sha256"] != ARCHIVE_SHA256:
        raise ValueError("Original archive verification failed")
    names = acquisition["files"]
    wavs = {PurePosixPath(p).name:p for p in names if str(PurePosixPath(p).parent) == "MDT2021S003/WAV"}
    txt = root/"metadata/MDT2021S003/TXT"
    if len(wavs)!=351 or {Path(x).stem for x in wavs} != {p.stem for p in txt.glob("*.txt")}:
        raise ValueError("Different original audio and annotation rosters")
    for p in txt.glob("*.txt"):
        if digest(p) != names["MDT2021S003/TXT/"+p.name]["sha256"]:
            raise ValueError(f"Original transcript changed: {p.name}")
    work = root/"publisher_recipe"
    work.mkdir(exist_ok=True)
    recipe = work/"prepare_magicdata_180h.py"
    if not recipe.is_file():
        response = requests.get(SCRIPT, timeout=30)
        response.raise_for_status()
        recipe.write_bytes(response.content)
    if digest(recipe) != SCRIPT_SHA:
        raise ValueError("Unknown publisher recipe")
    wave_dir = args.test_wavs.resolve() if args.test_wavs else root/"test_wav"
    if args.test_wavs and not wave_dir.is_dir():
        raise ValueError("Expected an existing test WAV directory")
    wave_dir.mkdir(exist_ok=True)
    source = recipe.read_text()
    for original, local in (("TXT",txt), ("WAV",wave_dir)):
        literal = f'"/home/chenyifan/Datasets_3/MDT2021S003/{original}"'
        if source.count(literal)!=1:
            raise ValueError("Publisher script input paths changed")
        source = source.replace(literal, repr(str(local)))
    # The author checks the entire archive's WAV directory listing and never opens a WAV here.
    # Supply that real inventory while extracting only the subsequently selected test waveforms.
    listdir = os.listdir
    def archive_list(path):
        return list(wavs) if Path(path) == wave_dir else listdir(path)
    with chdir(work), patch.object(os, "listdir", archive_list):
        exec(compile(source, str(recipe), "exec"), {"__name__":"__main__"})
    split = {subset: [line.split()[0] for line in (work/("wav.scp_"+subset)).read_text().splitlines()]
             for subset in ("train", "dev", "test")}
    roster = set(split["test"])
    ids = [sid for subset in split.values() for sid in subset]
    if [len(split[s]) for s in ("train","dev","test")] != [289,19,43] or len(set(ids))!=351:
        raise ValueError("Original split identity mismatch")
    verify_publisher_rosters(work, split, wave_dir.parent if args.test_wavs else None)
    selected = set(ids) if args.train_dev else roster
    if args.train_dev:
        args.train_dev = args.train_dev.resolve()
        args.train_dev.mkdir(parents=True, exist_ok=True)
    waves = {}
    with tempfile.TemporaryDirectory(dir=root) as scratch, tarfile.open(archive, mode="r|gz") as stream:
        for member in stream:
            path = PurePosixPath(member.name)
            if str(path.parent)!="MDT2021S003/WAV" or path.stem not in selected:
                continue
            if not member.isfile() or waves.get(path.stem) or member.size!=names[str(path)]["bytes"]:
                raise ValueError("Unexpected test member")
            dest = wave_dir/path.name
            tmp = Path(scratch)/path.name
            with tmp.open("wb") as target:
                shutil.copyfileobj(stream.extractfile(member),target,length=1<<20)
            original_hash = digest(tmp)
            extra = {}
            if path.stem not in roster:
                dest = args.train_dev / (path.stem+".flac")
                extra = dict(original_wav_sha256=original_hash, pcm_int16_le_sha256=lossless_training_wave(tmp,dest))
            elif dest.exists():
                if original_hash != digest(dest):
                    raise ValueError("Existing test waveform differs")
            elif args.test_wavs:
                raise FileNotFoundError(dest)
            else:
                tmp.replace(dest)
            tmp.unlink(missing_ok=True)
            info = sf.info(dest)
            waves[path.stem] = dict(path=str(dest), sha256=digest(dest), samples=info.frames,
                                    channels=info.channels, sample_rate=info.samplerate, seconds=info.duration, **extra)
    if set(waves)!=selected or any(x["sample_rate"]!=16000 for x in waves.values()):
        raise ValueError("Incomplete original audio")
    manifest = root/"test_manifest.jsonl"
    write_test_manifest(split["test"], waves, work/"rttm_gt_test", manifest)
    result = dict(recipe_url=SCRIPT, recipe_sha256=SCRIPT_SHA, splits=split, publisher_split_sha256=SPLIT_SHA,
        acquisition_sha256=digest(args.acquisition), test_rttm_sha256=digest(work/"rttm_gt_test"),
        manifest_sha256=digest(manifest), test_originals={s:waves[s] for s in split["test"]})
    if args.train_dev:
        result["train_dev_originals"] = {s:waves[s] for name in ("train","dev") for s in split[name]}
        result["partition_sha256"] = {}
        for subset in ("train","dev"):
            partition = args.train_dev / (subset + ".jsonl")
            reference = work/("rttm_gt_"+subset)
            write_partition_manifest(split[subset], waves, reference, partition, subset)
            result["partition_sha256"][subset] = dict(manifest=digest(partition), rttm=digest(reference))
    args.receipt.write_text(json.dumps(result, indent=2)+"\n")


if __name__ == "__main__":
    main()
