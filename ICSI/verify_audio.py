#!/usr/bin/env python3
"""Decode all ICSI SPH files and compare sample counts and embedded checksums.

Requires the locally built tools/sph2pipe-2.5/sph2pipe. WAV files are read
through the end and checked against the sample count declared in their header.
"""
import argparse
import array
import concurrent.futures
import datetime
import json
import re
import subprocess
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check_audio(name):
    path = ROOT / name
    if path.suffix == ".wav":
        with wave.open(str(path), "rb") as audio:
            expected = audio.getnframes() * audio.getnchannels() * audio.getsampwidth()
            actual = 0
            while block := audio.readframes(1024 * 1024):
                actual += len(block)
        if actual != expected:
            raise ValueError(f"WAV payload has {actual} bytes; expected {expected}")
        return {"path": name, "pcm_bytes": actual, "type": "wav"}
    with path.open("rb") as stream:
        header = stream.read(1024).decode("ascii")
    fields = dict(re.findall(r"(?m)^(\w+) -i (-?\d+)$", header))
    samples = int(fields["sample_count"]) * int(fields["channel_count"])
    checksum = int(fields["sample_checksum"]) & 65535
    if int(fields["sample_n_bytes"]) != 2:
        raise ValueError("Expected 16-bit PCM")
    # The temporary output also lets subprocess enforce a decode timeout.
    with tempfile.TemporaryFile(dir=ROOT / ".download") as pcm:
        result = subprocess.run(
            [str(ROOT / "tools/sph2pipe-2.5/sph2pipe"), "-f", "raw", "-p", str(path)],
            stdout=pcm, stderr=subprocess.PIPE, timeout=180,
        )
        if result.returncode or result.stderr:
            raise ValueError(f"Decoder exit {result.returncode}: {result.stderr.decode(errors='replace')}")
        actual = pcm.tell()
        if actual != samples * 2:
            raise ValueError(f"Decoded {actual} bytes; expected {samples * 2}")
        pcm.seek(0)
        calculated = 0
        while block := pcm.read(4 * 1024 * 1024):
            values = array.array("h")
            values.frombytes(block)
            calculated = (calculated + sum(values)) & 65535
    if calculated != checksum:
        raise ValueError(f"PCM checksum {calculated} differs from SPH header {checksum}")
    return {"path": name, "pcm_bytes": actual, "sample_checksum": calculated, "type": "sph"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    manifest = json.loads((ROOT / "download_manifest.json").read_text())
    files = [e["path"] for e in manifest["files"] if e["path"].endswith((".sph", ".wav"))]
    passed = []
    failures = []
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
        pending = {pool.submit(check_audio, name): name for name in files}
        for future in concurrent.futures.as_completed(pending):
            name = pending[future]
            try:
                passed.append(future.result())
                if len(passed) % 50 == 0 or len(passed) == len(files):
                    print(f"Audio verified: {len(passed)}/{len(files)}", flush=True)
            except Exception as exc:
                failures.append({"path": name, "error": str(exc)})
                print(f"FAILED {name}: {exc}", flush=True)
    report = {
        "started_at": started,
        "finished_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "expected_files": len(files), "verified_files": len(passed),
        "sph_checksum_verified": sum(r["type"] == "sph" for r in passed),
        "wav_payload_verified": sum(r["type"] == "wav" for r in passed),
        "decoded_pcm_bytes": sum(r["pcm_bytes"] for r in passed),
        "complete": len(passed) == len(files) and not failures, "failures": failures,
    }
    (ROOT / "audio_verification_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
