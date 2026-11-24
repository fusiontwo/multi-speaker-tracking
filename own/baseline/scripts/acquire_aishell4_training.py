"""Restore the complete AISHELL-4 training roster and downmix eight microphones without sample loss."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

from huggingface_hub import HfApi
import numpy as np
import requests
import soundfile as sf

from evaluation.io import digest, write_jsonl
from evaluation.http_range_stream import RangeStream
from scripts.prepare_beyond_domains import meeting

REV = "aada72727856313b19d4a030383c426364931dbf"
SIZES = {"train_L":7063541045,"train_M":25499868580,"train_S":14130002566}
BASE = "https://openslr.elda.org/resources/111"


def save(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2)+"\n")
    temp.replace(path)


def load_catalog(directory):
    p = directory / "publisher_files.json"
    if not p.exists():
        release = "AISHELL/AISHELL-4"
        api = HfApi()
        items = {}
        for part in SIZES:
            for i in api.list_repo_tree(release, part, recursive=True, revision=REV, repo_type="dataset"):
                if hasattr(i,"size"):
                    items[i.path] = dict(bytes=i.size, blob=i.blob_id, sha256=i.lfs.sha256 if i.lfs else None)
        save(p, dict(revision=REV, repository=release, items=items))
    x = json.loads(p.read_text())
    if x["revision"] != REV:
        raise ValueError("Catalog revision changed")
    return x["items"]


def mix(member, raw, directory, expected):
    name = PurePosixPath(member.name).stem
    dest, receipt = directory / (name+".flac"), directory / (name+".json")
    with tempfile.TemporaryFile(dir=directory) as scratch:
        shutil.copyfileobj(raw,scratch,length=1<<20)
        scratch.seek(0)
        original = hashlib.file_digest(scratch, "sha256").hexdigest()
        if expected and (expected["bytes"] != member.size or expected["sha256"] != original):
            raise ValueError(f"Independent publisher file differs: {member.name}")
        if receipt.exists():
            prior = json.loads(receipt.read_text())
            if prior["original_sha256"] != original or digest(dest) != prior["mono_sha256"]:
                raise ValueError(f"Different saved downmix: {name}")
            return prior
        partial = dest.with_suffix(".partial")
        scratch.seek(0)
        h = hashlib.sha256()
        with sf.SoundFile(scratch) as src, sf.SoundFile(partial, "w", 16000, 1, format="FLAC", subtype="PCM_24") as out:
            if (src.channels,src.samplerate,src.subtype) != (8,16000,"PCM_16"):
                raise ValueError(f"Unexpected waveform format: {name}")
            frames = len(src)
            for block in src.blocks(blocksize=65536,dtype="int16",always_2d=True):
                # Each eight-channel mean of int16 PCM is exact on this 19-bit grid.
                pcm = block.sum(axis=1,dtype=np.int32) * 8192
                out.write(pcm)
                h.update(pcm.astype("<i4",copy=False).tobytes())
        back = hashlib.sha256()
        with sf.SoundFile(partial) as f:
            if (f.channels,f.samplerate,len(f)) != (1,16000,frames):
                raise ValueError("Downmix changed the sample clock")
            for block in f.blocks(blocksize=65536,dtype="int32"):
                back.update(block.astype("<i4",copy=False).tobytes())
        if back.digest() != h.digest():
            raise ValueError("FLAC changed the arithmetic microphone mean")
        partial.replace(dest)
        result = dict(original_sha256=original, matched_publisher_hf=bool(expected), mono_sha256=digest(dest),
                      mono_int32le_sha256=h.hexdigest(), frames=frames)
        save(receipt,result)
        return result


class ArchiveReader:
    def __init__(self, raw):
        self.raw = raw
        self.sha = hashlib.sha256()
        self.length = 0

    def read(self, size):
        data = self.raw.read(size)
        self.sha.update(data)
        self.length += len(data)
        return data


@contextmanager
def archive_stream(url, part, references_only, connections=4):
    if references_only:
        headers = {"Range":"bytes=0-33554431", "Accept-Encoding":"identity"}
        with requests.get(url, headers=headers, stream=True, timeout=(15,90)) as response:
            response.raise_for_status()
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes 0-33554431/{SIZES[part]}":
                raise ValueError("Wrong archive prefix")
            yield ArchiveReader(response.raw)
    else:
        with RangeStream(url, connections=connections, attempts=25) as remote:
            if remote.length != SIZES[part] or not remote.etag:
                raise ValueError("Wrong archive length or missing publisher version")
            yield ArchiveReader(remote)


def restore(root, part, catalog, references_only, mirror=BASE, hashes_only=False, connections=4):
    local = root / part
    local.mkdir(exist_ok=True)
    suffix = "references" if references_only else ("compressed_members" if hashes_only else "complete")
    proof = local / (suffix + ".json")
    if proof.exists():
        old = json.loads(proof.read_text())
        for sid, row in old["references"].items():
            if digest(local / (sid+".rttm")) != row["sha256"]:
                raise ValueError(f"Changed reference: {sid}")
        for sid, row in ({} if hashes_only else old.get("audio",{})).items():
            if digest(local/(sid+".flac")) != row["mono_sha256"]:
                raise ValueError(f"Changed downmix: {sid}")
        return old
    refs, waves = {}, {}
    url = mirror + "/" + part + ".tar.gz"
    with archive_stream(url, part, references_only, connections) as source:
        with gzip.GzipFile(fileobj=source) as gz, tarfile.open(fileobj=gz,mode="r|") as tar:
            for member in tar:
                if not member.isfile():
                    continue
                p = PurePosixPath(member.name)
                if p.is_absolute() or ".." in p.parts or p.parts[0] != part:
                    raise ValueError(f"Unexpected archive member: {member.name}")
                sid = p.stem
                if p.parent == PurePosixPath(part,"TextGrid") and p.suffix == ".rttm":
                    data = tar.extractfile(member).read()
                    row = catalog.get(str(p))
                    if sid in refs:
                        raise ValueError(f"Duplicate RTTM: {sid}")
                    comparison = "unlisted"
                    if row:
                        for label, version in (("exact_bytes",data),("CRLF_to_LF",data.replace(b"\r\n",b"\n"))):
                            blob = hashlib.sha1(b"blob "+str(len(version)).encode()+b"\0"+version).hexdigest()
                            if len(version)==row["bytes"] and (hashlib.sha256(version).hexdigest()==row["sha256"] if row["sha256"] else blob==row["blob"]):
                                comparison = label
                                break
                        else:
                            raise ValueError(f"Publisher RTTM mismatch: {sid}")
                    ref = local/(sid+".rttm")
                    if ref.exists() and ref.read_bytes()!=data:
                        raise ValueError(f"Changed archive RTTM: {sid}")
                    ref.write_bytes(data)
                    if {l.split()[1] for l in data.decode().splitlines() if l.strip()} != {sid}:
                        raise ValueError(f"Wrong recording ID in {sid}")
                    refs[sid] = dict(sha256=digest(ref), publisher_hf_comparison=comparison)
                if p.parent == PurePosixPath(part,"wav") and p.suffix == ".flac":
                    if references_only:
                        break
                    if sid in waves:
                        raise ValueError(f"Duplicate recording: {sid}")
                    remote_row = catalog.get(str(p))
                    body = tar.extractfile(member)
                    if hashes_only:
                        checksum = hashlib.file_digest(body, "sha256").hexdigest()
                        if remote_row and (member.size != remote_row["bytes"] or checksum != remote_row["sha256"]):
                            raise ValueError(f"Original archive differs from publisher repository: {member.name}")
                        waves[sid] = dict(original_sha256=checksum, bytes=member.size)
                    else:
                        waves[sid]=mix(member,body,local,remote_row)
                    print(part,sid,len(waves),flush=True)
            if not references_only:
                while gz.read(1<<20):
                    pass
                if source.length!=SIZES[part] or set(refs)!=set(waves):
                    raise ValueError("Incomplete archive or unmatched waveforms")
    result=dict(partition=part,url=url,archive_bytes=SIZES[part],references=refs,processed_bytes=source.length,
                processed_sha256=source.sha.hexdigest(),full_archive_crc_verified=not references_only)
    if not references_only:
        result["audio"] = waves
    save(proof,result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("receipt",type=Path)
    p.add_argument("--references-only",action="store_true")
    p.add_argument("--archives-at-once", type=int, default=1, choices=range(1,4))
    a=p.parse_args()
    a.root.mkdir(exist_ok=True,parents=True)
    files=load_catalog(a.root)
    with ThreadPoolExecutor(a.archives_at_once) as pool:
        jobs = {name:pool.submit(restore, a.root, name, files, a.references_only) for name in SIZES}
        folds = {name:job.result() for name, job in jobs.items()}
    ids=Counter(s for group in folds.values() for s in group["references"])
    if len(ids)!=191 or set(ids.values())!={1}:
        raise ValueError(f"Incomplete original training roster: {len(ids)}")
    test=json.loads(Path("data_external/aishell4/receipt.json").read_text())
    held={Path(f["file"]).stem for f in test["files"] if f["file"].endswith(".flac")}
    if len(held)!=20 or held.intersection(ids):
        raise ValueError("Unexpected test recording in training")
    result=dict(publisher_hf_revision=REV,publisher_catalog_sha256=digest(a.root/"publisher_files.json"),
                references_only=a.references_only, registered_train=191, held_out_test=20,
                partitions={k:{s:v for s,v in value.items() if s not in ("references","audio")} for k,value in folds.items()},
                reference_counts={k:len(v["references"]) for k,v in folds.items()},
                by_recording={sid:dict(partition=k,reference=r,**({"audio":v["audio"][sid]} if not a.references_only else {}))
                              for k,v in folds.items() for sid,r in v["references"].items()})
    if not a.references_only:
        rows=[]
        for sid,r in sorted(result["by_recording"].items()):
            base=a.root/r["partition"]
            m=meeting("aishell4",sid,base/(sid+".flac"),r["audio"]["mono_sha256"],
                      base/(sid+".rttm"),r["reference"]["sha256"])
            m["split"]="train"
            rows.append(m)
        manifest=a.root/"train.jsonl"
        write_jsonl(manifest,rows)
        result["training_manifest_sha256"]=digest(manifest)
    save(a.receipt,result)
    print(result["reference_counts"],flush=True)


if __name__=="__main__":
    main()
