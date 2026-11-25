"""Resolve all PATSE room noise tracks against Microsoft DNS Git blobs and their LFS payloads."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
from tempfile import NamedTemporaryFile
from threading import local
import time
from urllib.parse import quote

import requests
from common.file_hash import sha256_file

PLAN = Path("data_external/patse_simulation/scenes.jsonl")
SETTINGS = Path("configs/patse_simulation.json")
sessions = local()


def resolve(repo):
    cfg = json.loads(SETTINGS.read_text())
    commit = cfg["dns_commit"]
    git = ["git","-C",str(repo)]
    tree = subprocess.check_output([*git,"rev-parse",commit+":datasets/noise"],text=True).strip()
    if tree != cfg["dns_noise_tree"]:
        raise ValueError("Different released DNS noise tree")
    entries = {}
    for line in subprocess.check_output([*git,"ls-tree","-z",tree]).split(b"\0"):
        if line:
            info, name = line.split(b"\t",1)
            entries[name.decode()] = info.split()[2].decode()
    rows = [json.loads(line) for line in PLAN.open()]
    blobs = [r["noise"]["git_blob"] for r in rows]
    raw = subprocess.check_output([*git,"cat-file","--batch"],input="".join(k+"\n" for k in blobs).encode())
    stream = io.BytesIO(raw)
    tracks = {}
    for row, oid in zip(rows,blobs,strict=True):
        name = row["noise"]["name"]
        header = stream.readline().decode().split()
        if len(header)!=3 or header[:2]!=[oid,"blob"] or entries.get(name)!=oid:
            raise ValueError(f"Wrong DNS path or Git object: {name}")
        content=stream.read(int(header[2]))
        match=re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n?",content)
        if (not match or stream.read(1)!=b"\n" or hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest()!=oid
                or name in tracks):
            raise ValueError(f"Invalid or repeated DNS pointer: {name}")
        tracks[name]=dict(scene=row["session"],split=row["split"],git_blob=oid,sha256=match[1].decode(),bytes=int(match[2]))
    if len(tracks)!=3360 or stream.read(1):
        raise ValueError("Incomplete original room-noise registration")
    hashes={k:{v["sha256"] for v in tracks.values() if v["split"]==k} for k in ("train","dev")}
    return dict(commit=commit,noise_tree=tree,plan_sha256=sha256_file(PLAN),sources=tracks,
                selected_per_split=dict(Counter(v["split"] for v in tracks.values())),
                cross_split_LFS_payloads=sorted(hashes["train"]&hashes["dev"]),
                unique_payloads=len(hashes["train"]|hashes["dev"]),
                bytes=sum({v["sha256"]:v["bytes"] for v in tracks.values()}.values()))


def retrieve(directory,commit,name,record):
    dest=directory/(record["sha256"]+".wav")
    if dest.is_file():
        if dest.stat().st_size!=record["bytes"] or sha256_file(dest)!=record["sha256"]:
            raise ValueError(f"Changed staged DNS recording: {name}")
        return
    if not hasattr(sessions,"http"):
        sessions.http=requests.Session()
    url=f"https://media.githubusercontent.com/media/microsoft/DNS-Challenge/{commit}/datasets/noise/"+quote(name,safe="")
    for attempt in range(5):
        with NamedTemporaryFile(dir=directory,prefix=".dns-",delete=False) as f:
            tmp=Path(f.name)
        try:
            with sessions.http.get(url,stream=True,timeout=(10,45)) as response:
                response.raise_for_status()
                with tmp.open("wb") as out:
                    for block in response.iter_content(262144):
                        out.write(block)
            if tmp.stat().st_size!=record["bytes"] or sha256_file(tmp)!=record["sha256"]:
                raise ValueError(f"DNS LFS transport differs: {name}")
            tmp.replace(dest)
            return
        except (requests.RequestException,ValueError):
            if attempt==4:raise
            time.sleep(2**attempt)
        finally:
            tmp.unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("git_directory",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--materialize",type=Path,help="Store the verified original payloads in the simulator noise directory")
    a=parser.parse_args()
    report=resolve(a.git_directory)
    if a.materialize:
        a.materialize.mkdir(parents=True,exist_ok=True)
        unique={r["sha256"]:(n,r) for n,r in report["sources"].items()}
        with ThreadPoolExecutor(8) as pool:
            for i,_ in enumerate(pool.map(lambda item:retrieve(a.materialize,report["commit"],*item),unique.values()),1):
                if i%200==0:print("verified",i,flush=True)
        report.update(verified_payloads=len(unique),directory=str(a.materialize))
    with a.output.open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
