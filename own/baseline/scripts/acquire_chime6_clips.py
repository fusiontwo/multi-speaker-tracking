"""Acquire synchronized S02 development clips from the official CC BY 4.0 archive."""

import argparse
import gzip
import hashlib
import io
import json
import re
import shutil
import tarfile
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

REVISION = "efe5ac217c6d630ecd9cb94786baa8cd355cce4b"
URL = f"https://huggingface.co/datasets/chimechallenge/chime6/resolve/{REVISION}/data/CHiME6_dev.tar.gz"
SIZE = 11252817655
SHA256 = "81d60c0778e0493f29187754cb84c8eb18d006e959d3d1fd066f773af33b556c"
STARTS = (60, 3600, 7200)
LENGTH = 120


def read_range(start, stop):
    for attempt in range(5):
        try:
            response = requests.get(
                URL, headers={"Range": f"bytes={start}-{stop - 1}"}, timeout=120
            )
            response.raise_for_status()
            if (
                response.headers.get("Content-Range")
                != f"bytes {start}-{stop - 1}/{SIZE}"
                or len(response.content) != stop - start
            ):
                raise IOError("Unexpected Content-Range or response size")
            return response.content
        except (requests.RequestException, IOError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


class ArchiveStream(io.RawIOBase):
    """Hash the original bytes in order with at most four ranges in flight."""

    def __init__(self, executor):
        self.executor = executor
        self.pending = []
        self.offset = 0
        self.block = memoryview(b"")
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, target):
        if not self.block:
            while self.offset < SIZE and len(self.pending) < 4:
                end = min(self.offset + 32 * 1024**2, SIZE)
                self.pending.append(self.executor.submit(read_range, self.offset, end))
                self.offset = end
            if not self.pending:
                return 0
            self.block = memoryview(self.pending.pop(0).result())
            self.digest.update(self.block)
        n = min(len(target), len(self.block))
        target[:n] = self.block[:n]
        self.block = self.block[n:]
        return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--full-dev",
        action="store_true",
        help="Keep the complete verified development audio and transcription archives in OUTPUT",
    )
    args = parser.parse_args()
    if args.full_dev:
        from scripts.acquire_aishell4_test import acquire

        root = args.output
        root.mkdir(parents=True, exist_ok=True)
        files = [
            ("CHiME6_dev.tar.gz", SIZE, SHA256),
            (
                "CHiME6_transcriptions.tar.gz",
                None,
                "d12a126cf0bc02af21120a6f4280740ceabd52de245104a11fd6dfe1acd19fa8",
            ),
        ]
        repo = "chimechallenge/chime6"
        res = requests.get(
            f"https://huggingface.co/api/datasets/{repo}/revision/{REVISION}",
            params={"blobs": "true"},
            timeout=30,
        )
        res.raise_for_status()
        release = res.json()
        if release["sha"] != REVISION:
            raise ValueError("Unexpected CHiME revision")
        items = {m["rfilename"]: m for m in release["siblings"]}
        missing = sum(
            items["data/" + name]["size"]
            for name, _, _ in files
            if not (root / name).exists()
        )
        if shutil.disk_usage(root).free < missing:
            raise OSError(f"Development archives need {missing} additional bytes")
        for name, size, digest in files:
            item = items["data/" + name]
            if item["lfs"]["sha256"] != digest or (
                size is not None and item["size"] != size
            ):
                raise ValueError(f"Unexpected archive metadata for {name}")
            acquire(item, root, repo=repo, revision=REVISION, local_name=name)
        return
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        parser.error("Choose a new destination")
    if shutil.disk_usage(out.parent).free < 600_000_000:
        parser.error("S02 PCM clips and a working margin need 600 MB free")
    rows = []
    with (
        tempfile.TemporaryDirectory(dir=out.parent) as tmp,
        ThreadPoolExecutor(4) as workers,
    ):
        stage = Path(tmp, "clips")
        stage.mkdir()
        stream = ArchiveStream(workers)
        with (
            io.BufferedReader(stream, 1 << 20) as raw,
            gzip.GzipFile(fileobj=raw) as gz,
        ):
            with tarfile.open(fileobj=gz, mode="r|", bufsize=1 << 20) as archive:
                for member in archive:
                    name = Path(member.name).name
                    if not member.isfile() or not re.fullmatch(
                        r"S02_(U\d+\.CH\d+|P\d+)\.wav", name
                    ):
                        continue
                    # Keep one original member in RAM. Never write the full archive to disk.
                    original = archive.extractfile(member).read()
                    with wave.open(io.BytesIO(original)) as wav:
                        rate, channels = wav.getframerate(), wav.getnchannels()
                        assert rate == 16000 and wav.getsampwidth() == 2
                        hashes = {}
                        for start in STARTS:
                            wav.setpos(start * rate)
                            data = wav.readframes(rate * LENGTH)
                            assert len(data) == rate * LENGTH * channels * 2
                            path = stage / str(start) / name
                            path.parent.mkdir(exist_ok=True)
                            with wave.open(str(path), "wb") as dst:
                                dst.setparams(wav.getparams())
                                dst.writeframes(data)
                            hashes[str(start)] = hashlib.sha256(
                                path.read_bytes()
                            ).hexdigest()
                        rows.append(
                            dict(
                                member=member.name,
                                source_sha256=hashlib.sha256(original).hexdigest(),
                                source_frames=wav.getnframes(),
                                channels=channels,
                                sample_rate=rate,
                                clip_sha256=hashes,
                            )
                        )
                        print(name, flush=True)
            while gz.read(1 << 20):
                pass
        if stream.digest.hexdigest() != SHA256 or not rows:
            raise IOError("Archive integrity or member selection failed")
        (stage / "receipt.json").write_text(
            json.dumps(
                dict(
                    url=URL,
                    compressed_bytes=SIZE,
                    sha256=SHA256,
                    starts_seconds=STARTS,
                    duration_seconds=LENGTH,
                    license="CC BY 4.0",
                    members=rows,
                ),
                indent=2,
            )
        )
        stage.rename(out)


if __name__ == "__main__":
    main()
