"""Stream publisher AliMeeting far-field archives and retain lossless array means and native labels."""
import argparse
from contextlib import ExitStack
import fcntl
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

import requests

from evaluation.http_range_stream import RangeStream
from evaluation.io import digest, read_jsonl, write_jsonl
from scripts.acquire_aishell4_training import mix, save
from scripts.acquire_alimeeting_test import CheckedStream
from scripts.prepare_beyond_domains import meeting

BASE = "https://speech-lab-share-data.oss-cn-shanghai.aliyuncs.com/AliMeeting/openlr/"
CONVERTER_REV = "692a034fd510f1720f547c2c91e0fbadc9c24bf2"
CONVERTER_SHA = "3f4bde18ae33dd281bf5af6696e92a515c8249ba12ab503ac47266ff57153455"
CONVERTER = f"https://raw.githubusercontent.com/yufan-aslp/AliMeeting/{CONVERTER_REV}/speaker/local/make_textgrid_rttm.py"
PARTS = {
    "dev": ("Eval_Ali", 3673718355, 5690990898831359168, "Eval_Ali/Eval_Ali_far"),
    "train": ("Train_Ali_far", 78639309701, 7416259116226311466, "Train_Ali_far"),
}
SID = r"R\d{4}_M\d{4}"
# Identities of the complete, CRC64-verified publisher archives. The paper reports 212 Train meetings.
FAR_RELEASE = {
    "dev": (8, "dc47343b2474b5ebcf458927e878155f6ddeb59c85e685b3645c32a1f9578d92",
            "95c4a76b459f2e134e62e5135e4f5327607f050c84d658b3984c952ef823fccb"),
    "train": (209, "98a5b2840704c7fb2ab3fdc7e5c63c25bd453528e0e32443938279bae8e200e7",
              "15b3a1d7bb7fea85e6bf1cc512ea2bf5dc979111654b41ab5b4d3c83bc98ca5a"),
}


def verify_release_identity(split, checksum, sessions):
    ids = sorted(sessions)
    roster = hashlib.sha256(("\n".join(ids)+"\n").encode()).hexdigest()
    if (len(ids), checksum, roster) != FAR_RELEASE[split]:
        raise ValueError(f"AliMeeting Far {split} archive or original recording roster differs")


def write_exact(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Different existing publisher artifact {path}")
    else:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
            temp.write(data)
        Path(temp.name).replace(path)


def organizer_converter(directory):
    response = requests.get(CONVERTER, timeout=30)
    response.raise_for_status()
    tool = directory / "make_textgrid_rttm.py"
    write_exact(tool, response.content)
    if digest(tool) != CONVERTER_SHA:
        raise ValueError("Different organizer TextGrid conversion program")
    return tool


def organizer_rttm(tool, directory, sid, grid):
    ref = directory / (sid + ".rttm")
    with tempfile.TemporaryDirectory(dir=directory) as temp:
        rttm = Path(temp) / "reference.rttm"
        subprocess.run([sys.executable, str(tool), "--input_textgrid_file", str(grid),
                        "--output_rttm_file", str(rttm), "--uttid", sid], check=True)
        write_exact(ref, rttm.read_bytes())
    return ref


def validated_partition(split, manifest, receipt):
    release = json.loads(receipt.read_text())
    archive, size, crc, _ = PARTS[split]
    rows = read_jsonl(manifest)
    by_id = {r["session"]: r for r in rows}
    verify_release_identity(split, release["archive_sha256"], by_id)
    if (release["split"] != split or release["url"] != BASE + archive + ".tar.gz"
            or (release["archive_bytes"], release["archive_crc64"]) != (size, crc)
            or len(by_id) != release["sessions"] or len(rows) != len(by_id)
            or by_id.keys() != release["recordings"].keys() or by_id.keys() != release["annotations"].keys()
            or not by_id or (split == "dev" and len(by_id) != 8)
            or set(release["excluded_test_sessions"]).intersection(by_id)
            or len(set(release["excluded_test_sessions"])) != 20
            or release["converter_sha256"] != CONVERTER_SHA or digest(manifest) != release["manifest_sha256"]):
        raise ValueError(f"Incorrect publisher archive, manifest or roster for {split}")
    for sid, row in by_id.items():
        audio = release["recordings"][sid]
        annotation = release["annotations"][sid]
        if digest(annotation["path"]) != annotation["grid_sha256"]:
            raise ValueError(f"Changed original TextGrid for {sid}")
        expected = meeting("alimeeting-far", sid, Path(audio["path"]), audio["mono_sha256"],
                           Path(annotation["rttm"]), annotation["rttm_sha256"])
        expected["split"] = split
        if row != expected:
            raise ValueError(f"Mismatch in waveform, speaker labels or UEM for {sid}")
    return rows, set(release["excluded_test_sessions"])


def restore(split, directory, test_receipt, output, connections):
    directory.mkdir(exist_ok=True, parents=True)
    archive, size, checksum, far_root = PARTS[split]
    url = BASE + archive + ".tar.gz"
    release = json.loads(test_receipt.read_text())
    held = set(release["references"])
    if len(held) != 20 or held != {Path(n).stem.rsplit("_", 1)[0] for n in release["audio"] if "/Test_Ali_far/" in n}:
        raise ValueError("Test set does not have 20 distinct annotated far-field meetings")
    tool = organizer_converter(directory)
    audio, labels = {}, {}
    far = PurePosixPath(far_root)
    with ExitStack() as stack:
        lock = stack.enter_context((directory / ".acquire.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        remote = stack.enter_context(RangeStream(url, connections=connections, chunk_bytes=8<<20, attempts=12))
        if remote.length != size or not remote.etag:
            raise ValueError("Publisher archive size or object version changed")
        source = CheckedStream(remote)
        gz = stack.enter_context(gzip.GzipFile(fileobj=source))
        with tarfile.open(fileobj=gz, mode="r|", bufsize=1<<20) as bundle:
            for item in bundle:
                name = PurePosixPath(item.name)
                if name.is_absolute() or ".." in name.parts or name.parts[0] != archive:
                    raise ValueError(f"Unexpected publisher path {name}")
                if not item.isfile():
                    continue
                if name.parent == far / "audio_dir" and name.suffix.lower() == ".wav":
                    identity = re.fullmatch(f"({SID})_MS[0-9]+", name.stem)
                    if not identity or identity[1] in audio or identity[1] in held:
                        raise ValueError(f"Ambiguous, duplicate or test recording {name}")
                    # Stage just one raw WAV plus the worst-case encoded mono output.
                    if shutil.disk_usage(directory).free < 80*2**30 + 2*item.size:
                        raise OSError("Insufficient disk space for the next original waveform")
                    result = mix(item, bundle.extractfile(item), directory, None)
                    audio[identity[1]] = dict(**result, original_member=str(name), source_bytes=item.size,
                                               path=str(directory / (name.stem + ".flac")))
                    print(split, len(audio), name, remote.position, size, flush=True)
                elif name.parent == far / "textgrid_dir" and name.suffix.lower() == ".textgrid":
                    if not re.fullmatch(SID, name.stem) or name.stem in labels or name.stem in held or item.size > 8<<20:
                        raise ValueError(f"Invalid, duplicate or test annotation {name}")
                    grid = directory / name.name
                    write_exact(grid, bundle.extractfile(item).read())
                    labels[name.stem] = dict(original_member=str(name), grid_sha256=digest(grid), path=str(grid))
        while gz.read(1<<20):
            pass
        if remote.position != size or source.crc != checksum:
            raise ValueError("Original archive CRC64 differs")
        sha = source.sha.hexdigest()
    verify_release_identity(split, sha, audio)
    if audio.keys() != labels.keys():
        raise ValueError(f"Incomplete original far-field pairs: audio={sorted(audio.keys()-labels)}, grid={sorted(labels.keys()-audio)}")
    rows = []
    for sid in sorted(audio):
        info = audio[sid]
        ref = organizer_rttm(tool, directory, sid, labels[sid]["path"])
        labels[sid].update(rttm=str(ref), rttm_sha256=digest(ref))
        row = meeting("alimeeting-far", sid, Path(info["path"]), info["mono_sha256"], ref, digest(ref))
        if not row["utterances"] or any(u["end"] <= u["start"] for u in row["utterances"]):
            raise ValueError(f"Invalid organizer RTTM for {sid}")
        row["split"] = split
        rows.append(row)
    manifest = directory / "meetings.jsonl"
    write_jsonl(manifest, rows)
    save(output, dict(split=split, url=url, archive_bytes=size, archive_sha256=sha, archive_crc64=checksum,
                      converter_url=CONVERTER, converter_sha256=CONVERTER_SHA, test_receipt_sha256=digest(test_receipt),
                      excluded_test_sessions=sorted(held), manifest_sha256=digest(manifest), recordings=audio,
                      annotations=labels, sessions=len(rows), collection_paper_count=8 if split=="dev" else 212,
                      samples=sum(r["frames"] for r in audio.values()), microphone="arithmetic mean of eight original PCM16 channels, stored exactly as PCM24"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("split", choices=PARTS)
    for name in ("directory", "test_receipt", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--connections", type=int, choices=range(1, 13), default=6)
    args = p.parse_args()
    restore(args.split, args.directory, args.test_receipt, args.output, args.connections)
