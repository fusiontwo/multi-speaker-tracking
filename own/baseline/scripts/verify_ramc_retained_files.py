"""Verify all retained RAMC training, development and test waveforms and original annotations."""
import argparse
import hashlib
import json
from pathlib import Path

import soundfile as sf

from common.file_hash import sha256_file
from scripts.acquire_magicdata_ramc import ARCHIVE_SHA256, SIZE


def verify(root, archive_proof, partition_proof, verify_transport):
    archive, partitions = [json.loads(p.read_text()) for p in (archive_proof, partition_proof)]
    inputs = partitions["test_originals"] | partitions["train_dev_originals"]
    ids = {Path(name).stem for name in archive["files"] if name.endswith(".wav")}
    if (ids != inputs.keys() or len(ids) != 351 or partitions["acquisition_sha256"] != sha256_file(archive_proof)
            or not archive["gzip_crc_verified"] or archive["bytes"] != SIZE or archive["archive_sha256"] != ARCHIVE_SHA256):
        raise ValueError("Changed original release or partition manifest")
    if verify_transport:
        pack = root / "MagicData-RAMC.tar.gz"
        if pack.stat().st_size != SIZE or sha256_file(pack) != ARCHIVE_SHA256:
            raise ValueError("Changed original archive")

    assets = {}
    for sid, row in sorted(inputs.items()):
        path = Path(row["path"])
        if sha256_file(path) != row["sha256"]:
            raise ValueError(f"Changed retained file {sid}")
        info = dict(file=str(path.relative_to(Path.cwd())), sha256=row["sha256"], samples=row["samples"])
        if "pcm_int16_le_sha256" in row:
            checksum = hashlib.sha256()
            with sf.SoundFile(path) as wave:
                if (len(wave), wave.samplerate, wave.channels) != (row["samples"], 16000, 1):
                    raise ValueError(f"Changed retained sample clock {sid}")
                for block in wave.blocks(blocksize=65536, dtype="int16"):
                    checksum.update(block.astype("<i2", copy=False).tobytes())
            info["original_pcm_sha256"] = checksum.hexdigest()
            if checksum.hexdigest() != row["pcm_int16_le_sha256"]:
                raise ValueError(f"Different original PCM at {sid}")
        assets[sid] = info
    metadata = {}
    for name, member in archive["files"].items():
        if name.endswith(".wav"):
            continue
        path = root / "metadata" / name
        if path.stat().st_size != member["bytes"] or sha256_file(path) != member["sha256"]:
            raise ValueError(f"Changed annotation {name}")
        metadata[name] = member["sha256"]
    if len(metadata) != 360:
        raise ValueError("Incomplete metadata")
    return dict(waves=assets, metadata=metadata)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "archive_proof", "partition_proof", "retained_proof"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--verify-transport",action="store_true")
    args = parser.parse_args()
    expected = json.loads(args.retained_proof.read_text())
    verified = verify(args.root, args.archive_proof, args.partition_proof, args.verify_transport)
    if any(expected[key] != records for key, records in verified.items()):
        raise ValueError("Changed retained RAMC inventory")
    print(len(verified["waves"]), len(verified["metadata"]))
