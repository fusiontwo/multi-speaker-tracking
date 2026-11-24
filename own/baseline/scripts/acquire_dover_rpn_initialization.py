"""Download and inspect the original RPNSD telephone pretraining checkpoint linked by its authors."""
import argparse
import json
from pathlib import Path
import subprocess

import requests
import torch

from common.file_hash import sha256_file


FILE_ID = "1EYhTADveeeMlu2J3AqzkITcKXZhbNmUa"
URL = "https://drive.usercontent.google.com/download"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo","weights","receipt"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    readme = args.repo/"README.md"
    if FILE_ID not in readme.read_text():
        raise ValueError("Author link changed")
    args.weights.parent.mkdir(parents=True,exist_ok=True)
    params = {"id":FILE_ID,"export":"download","confirm":"t"}
    with requests.get(URL,params=params,headers={"Range":"bytes=0-31"},stream=True,timeout=(15,60)) as r:
        r.raise_for_status()
        if r.status_code != 206 or not r.headers["Content-Range"].startswith("bytes 0-31/"):
            raise ValueError("Could not identify original checkpoint size")
        size = int(r.headers["Content-Range"].split("/")[-1])
        prefix = r.raw.read(32)
    if not args.weights.exists():
        tmp = args.weights.with_suffix(".partial")
        with tmp.open("ab") as stream:
            while stream.tell() < size:
                start = stream.tell()
                end = min(start+8*1024**2,size)-1
                with requests.get(URL,params={**params,"part":str(start)},headers={"Range":f"bytes={start}-{end}"},
                                  timeout=(20,90),stream=True) as r:
                    r.raise_for_status()
                    if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                        raise ValueError("Incorrect original file range")
                    data = r.raw.read(end-start+2)
                    if len(data) != end-start+1:
                        raise ValueError("Truncated range")
                    stream.write(data)
                print(stream.tell(),size,flush=True)
        if tmp.stat().st_size != size:
            raise ValueError("Downloaded checkpoint has wrong size")
        tmp.replace(args.weights)
    with args.weights.open("rb") as f:
        if args.weights.stat().st_size != size or f.read(32) != prefix:
            raise ValueError("Unexpected checkpoint size or prefix")
    saved=torch.load(args.weights,map_location="cpu",weights_only=True)
    keys = [k for k,v in saved.items() if isinstance(v,dict) and any(torch.is_tensor(x) for x in v.values())]
    if len(keys)!=1:
        raise ValueError(f"Cannot identify model state from {list(saved)}")
    tensors = {k:list(v.shape) for k,v in saved[keys[0]].items() if torch.is_tensor(v)}
    result=dict(source_url=f"https://drive.google.com/file/d/{FILE_ID}/view",author_readme_sha256=sha256_file(readme),
                repo_commit=subprocess.check_output(["git","-C",str(args.repo),"rev-parse","HEAD"],text=True).strip(),
                bytes=size,sha256=sha256_file(args.weights),checkpoint_keys=list(saved),model_key=keys[0],tensors=tensors,
                scope="Author's telephone-corpus pretraining. AMI force-aligned adaptation weights used in DOVER-Lap are a separate model.")
    with args.receipt.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
