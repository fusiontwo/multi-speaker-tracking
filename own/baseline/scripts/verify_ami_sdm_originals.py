"""Compare the restored SDM splits to all original waveform bytes from the OpenSLR AMI archive."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile

from evaluation.http_range_stream import RangeStream
from evaluation.io import digest
from scripts.acquire_aishell4_training import ArchiveReader, save


def original_archive(url, directory):
    directory.mkdir(parents=True,exist_ok=True)
    receipts = {}
    with RangeStream(url,connections=4,attempts=12) as remote:
        if remote.length != 7494038612 or not remote.etag:
            raise ValueError("Wrong OpenSLR SLR16 Array1-01 archive identity")
        source = ArchiveReader(remote)
        with gzip.GzipFile(fileobj=source) as gz, tarfile.open(fileobj=gz,mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                path = PurePosixPath(member.name)
                sid = path.parts[0]
                if (len(path.parts) != 3 or path.parts[1] != "audio"
                        or path.name != sid+".Array1-01.wav" or sid in receipts):
                    raise ValueError(f"Unexpected publisher member {member.name}")
                with tar.extractfile(member) as wave:
                    identity = hashlib.file_digest(wave,"sha256").hexdigest()
                row = dict(member=str(path),bytes=member.size,wav_sha256=identity)
                receipt = directory/(sid+".json")
                if receipt.exists() and json.loads(receipt.read_text()) != row:
                    raise ValueError(f"Previously observed original member changed: {sid}")
                save(receipt,row)
                receipts[sid] = row
                print(sid, member.size, identity, flush=True)
            while gz.read(1024**2):
                pass
        if source.length != remote.length:
            raise ValueError("Incomplete compressed AMI archive")
        return dict(source=url,bytes=source.length,archive_sha256=source.sha.hexdigest(),
                    etag=remote.etag,gzip_crc_verified=True,members=receipts)


def compare(archive, restored, official_test):
    release = json.loads(restored.read_text())
    sets = {split: {s:r["wav_sha256"] for s,r in section["recordings"].items()}
            for split,section in release["splits"].items()}
    sets["test"] = {s:r["sha256"] for s,r in json.loads(official_test.read_text()).items()}
    if {s:len(v) for s,v in sets.items()} != dict(train=134,dev=18,test=16):
        raise ValueError("Incomplete split comparison")
    archive_rows = archive["members"]
    mismatches = {s:dict(split=split,original=archive_rows.get(s),snapshot=h)
                  for split,records in sets.items() for s,h in records.items()
                  if archive_rows.get(s,{}).get("wav_sha256") != h}
    return dict(original=archive,restored_sha256=digest(restored),official_test_sha256=digest(official_test),
                split_sizes={k:len(v) for k,v in sets.items()},mismatches=mismatches,
                complete_byte_agreement=not mismatches)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("restored",type=Path)
    parser.add_argument("official_test",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--url",default="https://openslr.elda.org/resources/16/Array1-01.tar.gz")
    args=parser.parse_args()
    archive_file=args.directory/"archive.json"
    if archive_file.is_file():
        archive=json.loads(archive_file.read_text())
        if archive["source"] != args.url or not archive["gzip_crc_verified"]:
            raise ValueError("Changed or incomplete archive")
    else:
        archive=original_archive(args.url,args.directory)
        save(archive_file,archive)
    result=compare(archive,args.restored,args.official_test)
    save(args.output,result)
    if result["mismatches"]:
        raise SystemExit("Original-byte mismatch; review the listed recordings")
