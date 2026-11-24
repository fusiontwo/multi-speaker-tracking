"""Recover the AMI export and original Kaldi train/dev/test annotations for the DOVER front end."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from decimal import Decimal
import gzip
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import requests
import soundfile as sf

from common.file_hash import sha256_file


URL = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_manual_annotations_v1.6.1_export.gzip"
MIRROR = "https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus"


def fetch(url, dest):
    with requests.get(url, params={"download":"original"}, timeout=(15,90), stream=True) as res:
        res.raise_for_status()
        if res.status_code != 200:
            raise ValueError(f"Expected full original file at {url}, got {res.status_code}")
        with dest.open("wb") as out:
            for block in res.raw.stream(1 << 20, decode_content=False):
                out.write(block)
        if "Content-Length" in res.headers and int(res.headers["Content-Length"]) != dest.stat().st_size:
            raise ValueError(f"Truncated download at {url}")


def fetch_audio(url, dest):
    def part(start, stop):
        for attempt in range(3):
            try:
                with requests.get(url, params={"start":start,"stop":stop},
                                  headers={"Range":f"bytes={start}-{stop}","Accept-Encoding":"identity"},
                                  stream=True, timeout=(12,45)) as response:
                    response.raise_for_status()
                    content_range = response.headers.get("Content-Range","")
                    if response.status_code != 206 or not content_range.startswith(f"bytes {start}-{stop}/"):
                        raise ValueError(f"Invalid audio range at {url}")
                    length = int(content_range.rsplit("/",1)[1])
                    raw = response.raw.read(stop-start+2)
                    if len(raw) != stop-start+1:
                        raise IOError("Short audio range")
                    return length,raw
            except (requests.RequestException, OSError):
                if attempt==2:
                    raise
                time.sleep(2**attempt)
    total, header = part(0,63)
    if header[:4] not in (b"RIFF",b"RF64") or total<64:
        raise ValueError(f"Not a complete WAVE header at {url}")
    block = 2**20
    ranges = [(start, min(total,start+block)-1) for start in range(64,total,block)]
    with ThreadPoolExecutor(4) as pool, dest.open("wb") as stream:
        stream.write(header)
        for size,data in pool.map(lambda span:part(*span),ranges):
            if size!=total:
                raise ValueError("Audio changed between ranges")
            stream.write(data)
    if dest.stat().st_size != total:
        raise ValueError("Incomplete source audio")


def train_audio(sid, folder, *, url=None, download=fetch_audio, expected_sha=None):
    url = url or f"{MIRROR}/{sid}/audio/{sid}.Mix-Headset.wav"
    dest = folder / (sid + ".flac")
    proof = folder / (sid + ".json")
    if dest.exists() and proof.exists():
        row = json.loads(proof.read_text())
        if row["flac_sha256"] != sha256_file(dest) or row["source"] != url:
            raise ValueError(f"Changed saved original for {sid}")
        if expected_sha is not None and row["wav_sha256"] != expected_sha:
            raise ValueError(f"Changed source WAV for {sid}")
        return row
    with tempfile.TemporaryDirectory(dir=folder) as work:
        wav, compressed = Path(work)/"original.wav", Path(work)/"audio.flac"
        download(url, wav)
        wav_sha = sha256_file(wav)
        if expected_sha is not None and wav_sha != expected_sha:
            raise ValueError(f"Source WAV digest mismatch for {sid}")
        with sf.SoundFile(wav) as a:
            if a.channels < 1 or (a.samplerate, a.subtype) != (16000, "PCM_16"):
                raise ValueError(f"Unexpected headset format for {sid}")
            frames, channels = len(a), a.channels
            multichannel_differences = 0
            with sf.SoundFile(compressed, "w", 16000, 1, subtype="PCM_16") as b:
                for block in a.blocks(blocksize=65536, dtype="int16", always_2d=True):
                    # The original Kaldi wav.scp runs sox with remix 1.
                    multichannel_differences += int(np.count_nonzero(block != block[:, :1]))
                    b.write(block[:, 0])
        with sf.SoundFile(wav) as a, sf.SoundFile(compressed) as b:
            if len(a) != len(b) or any(not np.array_equal(x[:, 0], b.read(len(x),dtype="int16")) for x in a.blocks(blocksize=65536,dtype="int16",always_2d=True)):
                raise ValueError(f"Lossless conversion mismatch for {sid}")
        row = dict(session=sid, source=url, wav_sha256=wav_sha, flac_sha256=sha256_file(compressed), frames=frames, source_channels=channels,
                   selected_channel_zero_based=0, source_samples_different_from_first_channel=multichannel_differences)
        compressed.replace(dest)
        staged = Path(work)/"receipt.json"
        staged.write_text(json.dumps(row, indent=2)+"\n")
        staged.replace(proof)
    print(sid, frames, flush=True)
    return row


def normalized_rttm(path):
    rows = Counter()
    for line in path.read_text().splitlines():
        if line.strip():
            cols = line.split()
            rows[(cols[1].removesuffix(".Mix-Headset"),cols[7],Decimal(cols[3]),Decimal(cols[4]))] += 1
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("paper_reference", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--audio", action="store_true")
    args = parser.parse_args()
    local = args.recipe/"local"
    args.work.mkdir(parents=True, exist_ok=True)
    args.evidence.mkdir(parents=True, exist_ok=True)
    source = args.work/"source.gzip"
    if not source.exists():
        temporary = source.with_suffix(".partial")
        fetch(URL,temporary)
        gzip.decompress(temporary.read_bytes())
        temporary.replace(source)
    raw = gzip.decompress(source.read_bytes()).decode()
    clean = args.work/"transcripts1"
    clean.write_text("".join(line for line in raw.splitlines(keepends=True) if not line.lower().startswith(("found","obs"))))
    transcript = args.work/"transcripts2"
    subprocess.run(["perl",str(local/"ami_split_segments.pl"),str(clean),str(transcript)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    spec = importlib.util.spec_from_file_location("kaldi_ami_prepare",local/"prepare_data.py")
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    segments = native.read_annotations(str(transcript))
    splits = {}
    seen = set()
    for part in ["train","dev","eval"]:
        roster = set((local/f"split_{part}.orig").read_text().split())
        if seen & roster:
            raise ValueError("Overlapping Kaldi splits")
        seen.update(roster)
        selected = [s for s in segments if s.reco_id in roster]
        directory = args.evidence/part
        directory.mkdir(exist_ok=True)
        native.write_output(selected,str(directory),0.025)
        rttm = directory/"rttm.annotation"
        actual = {row[0] for row in normalized_rttm(rttm)}
        if not actual or actual - roster:
            raise ValueError(f"Invalid reconstructed {part} labels")
        splits[part] = dict(declared=sorted(roster), annotated=sorted(actual),
                            ids_without_annotation=sorted(roster-actual),rttm_sha256=sha256_file(rttm))
    release = normalized_rttm(args.paper_reference)
    replay = normalized_rttm(args.evidence/"eval/rttm.annotation")
    comparison = dict(meeting_suffix_normalized=True, released_rows=sum(release.values()), replay_rows=sum(replay.values()), identical_rows=sum((release & replay).values()))
    receipts = dict(annotation_url=URL,export_sha256=sha256_file(source), splits=splits, test_vs_released=comparison,
                    original_source_sha256={name:sha256_file(local/name) for name in ["ami_split_segments.pl","prepare_data.py","split_train.orig","split_dev.orig","split_eval.orig"]})
    (args.evidence/"dataset.json").write_text(json.dumps(receipts,indent=2)+"\n")
    print(comparison, flush=True)
    if args.audio:
        folder = args.work/"train_audio"
        folder.mkdir(exist_ok=True)
        eligible = splits["train"]["annotated"]
        rows,errors = [],{}
        with ThreadPoolExecutor(3) as pool:
            jobs = {pool.submit(train_audio,sid,folder):sid for sid in eligible}
            for job in as_completed(jobs):
                sid = jobs[job]
                try:
                    rows.append(job.result())
                except (requests.RequestException, OSError, ValueError) as exc:
                    errors[sid] = str(exc)
                    print(sid, repr(exc), flush=True)
        rows.sort(key=lambda r:r["session"])
        if errors:
            (args.evidence/"audio_incomplete.json").write_text(json.dumps(dict(
                verified=[r["session"] for r in rows],errors=errors),indent=2)+"\n")
            raise RuntimeError(f"{len(errors)} unavailable recordings; rerun reuses all verified FLACs")
        if len({row["session"] for row in rows}) != len(eligible):
            raise ValueError("Incomplete training audio")
        (args.evidence/"audio.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__ == "__main__":
    main()
