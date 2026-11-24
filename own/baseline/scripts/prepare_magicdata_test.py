"""Run the publisher's split/RTTM generator and materialize its full 43-recording test."""
import argparse
from contextlib import chdir
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from unittest.mock import patch

import requests
import soundfile as sf

from evaluation.io import digest, write_jsonl

REV = "3f945d23f3707fd2a7972f6730ebc5053d5f15bb"
SCRIPT = f"https://raw.githubusercontent.com/MagicHub-io/MagicData-RAMC/{REV}/sd/scripts/prepare_magicdata_180h.py"
SCRIPT_SHA = "ba07aa0ee4f2cf42cb2861552a1148626c6ef0c15dc79c0e33d1a283bf935292"


def write_test_manifest(ids, waves, rttm, manifest):
    annotations = {sid:[] for sid in ids}
    for line in rttm.read_text().splitlines():
        _, sid, _, start, duration, _, _, speaker, *_ = line.split()
        annotations[sid].append(dict(speaker=speaker, start=float(start), end=float(start)+float(duration)))
    rows = []
    for sid in ids:
        wave = waves[sid]
        if not annotations[sid]:
            raise ValueError("Empty publisher RTTM")
        rows.append(dict(dataset="magicdata-ramc", session=sid, split="test", uem=[[0.,wave["seconds"]]],
                         leakage_group="magicdata-ramc:"+sid, utterances=annotations[sid],
                         recordings=[dict(recording="original", channels=wave["channels"],
                                          audio_paths=[wave["path"]], duration=wave["seconds"])]))
    write_jsonl(manifest, rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("acquisition", type=Path)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    archive = root / "MagicData-RAMC.tar.gz"
    acquisition = json.loads(args.acquisition.read_text())
    if not acquisition["gzip_crc_verified"] or digest(archive) != acquisition["archive_sha256"]:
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
    wave_dir = root/"test_wav"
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
    waves = {}
    with tarfile.open(archive, mode="r|gz") as stream:
        for member in stream:
            path = PurePosixPath(member.name)
            if str(path.parent)!="MDT2021S003/WAV" or path.stem not in roster:
                continue
            if not member.isfile() or waves.get(path.stem) or member.size!=names[str(path)]["bytes"]:
                raise ValueError("Unexpected test member")
            dest = wave_dir/path.name
            tmp = dest.with_suffix(".partial")
            with tmp.open("wb") as target:
                shutil.copyfileobj(stream.extractfile(member),target,length=1<<20)
            if dest.exists() and digest(tmp)!=digest(dest):
                raise ValueError("Existing test waveform differs")
            tmp.replace(dest)
            info = sf.info(dest)
            waves[path.stem] = dict(path=str(dest), sha256=digest(dest), samples=info.frames,
                                    channels=info.channels, sample_rate=info.samplerate, seconds=info.duration)
    if set(waves)!=roster or any(x["sample_rate"]!=16000 for x in waves.values()):
        raise ValueError("Incomplete original test audio")
    manifest = root/"test_manifest.jsonl"
    write_test_manifest(split["test"], waves, work/"rttm_gt_test", manifest)
    args.receipt.write_text(json.dumps(dict(recipe_url=SCRIPT, recipe_sha256=SCRIPT_SHA, splits=split,
        acquisition_sha256=digest(args.acquisition), test_rttm_sha256=digest(work/"rttm_gt_test"),
        manifest_sha256=digest(manifest), test_originals=waves), indent=2)+"\n")


if __name__ == "__main__":
    main()
