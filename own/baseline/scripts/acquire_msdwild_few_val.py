"""Fetch only the 490 recordings in the publisher's few.val split and verify both public releases."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import tempfile
import time

from huggingface_hub import HfApi
import requests
import soundfile as sf

from evaluation.io import digest

REPO = "taocode/MSDWild"
HF = "f3aba2d99e1c0538afec63c913bb7d3f35b25e88"
GH = "b9f97946f7001e86f643d893811fbded918407bc"
HUB = f"https://huggingface.co/datasets/{REPO}/resolve/{HF}"
GITHUB = f"https://raw.githubusercontent.com/X-LANCE/MSDWILD/{GH}"
FOLDS = {"train":"few.train","dev":"many.val","test":"few.val"}


def raw(url):
    r=requests.get(url,timeout=(15,90))
    r.raise_for_status()
    return r.content


def fetch(root, entry):
    path=root/Path(entry.path).name
    sha=entry.lfs.sha256
    if not path.exists():
        for attempt in range(4):
            try:
                with requests.get(HUB+"/"+entry.path,stream=True,timeout=(15,90)) as response:
                    response.raise_for_status()
                    with tempfile.NamedTemporaryFile(dir=root,delete=False) as output:
                        tmp=Path(output.name)
                        try:
                            for block in response.iter_content(1<<18):
                                output.write(block)
                            output.flush()
                            if tmp.stat().st_size!=entry.size or digest(tmp)!=sha:
                                raise ValueError(f"Wrong author waveform {entry.path}")
                            tmp.replace(path)
                        finally:
                            tmp.unlink(missing_ok=True)
                break
            except (requests.RequestException,OSError,ValueError):
                if attempt==3: raise
                time.sleep(2**attempt)
    if path.stat().st_size!=entry.size or digest(path)!=sha:
        raise ValueError(f"Changed original recording {path}")
    info=sf.info(path)
    if (info.samplerate,info.channels,info.subtype)!=(16000,1,"PCM_16"):
        raise ValueError(f"Unexpected audio for {path}")
    return path.stem,dict(path=str(path),sha256=sha,bytes=entry.size,frames=info.frames)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("receipt",type=Path)
    a=p.parse_args()
    a.root.mkdir(parents=True,exist_ok=True)
    audio=a.root/"wav"
    audio.mkdir(exist_ok=True)
    groups={}
    refs={}
    for fold,name in FOLDS.items():
        key=name+".rttm"
        git=raw(GITHUB+"/rttms/"+key)
        hub=raw(HUB+"/rttm_label/"+key)
        if git!=hub:
            raise ValueError("Reference differs between publisher distributions: "+key)
        groups[fold]={l.split()[1] for l in git.decode().splitlines() if l.strip()}
        refs[fold]=hashlib.sha256(git).hexdigest()
        path=a.root/key
        if path.is_file() and path.read_bytes()!=git:
            raise ValueError("Different saved reference")
        path.write_bytes(git)
    ids=groups["test"]
    if len(ids)!=490 or any(groups[x]&groups[y] for x,y in (("train","test"),("dev","test"),("train","dev"))):
        raise ValueError("Unexpected original split or shared recording")
    entries=[e for e in HfApi().list_repo_tree(REPO,"raw_wav",repo_type="dataset",revision=HF)
             if Path(e.path).stem in ids]
    if {Path(e.path).stem for e in entries}!=ids or len(entries)!=len(ids) or any(e.lfs is None for e in entries):
        raise ValueError("Incomplete publisher audio catalog")
    with ThreadPoolExecutor(4) as pool:
        waves={}
        for i,(sid,item) in enumerate(pool.map(lambda e:fetch(audio,e),entries),1):
            waves[sid]=item
            if i%25==0: print(i,len(entries),flush=True)
    proof=dict(hf_revision=HF,github_revision=GH,split_mapping=FOLDS,splits={k:len(v) for k,v in groups.items()},
               reference_sha256=refs,sample_rate=16000,channels=1,recordings=waves,
               bytes=sum(v["bytes"] for v in waves.values()),seconds=sum(v["frames"] for v in waves.values())/16000)
    temp=a.receipt.with_suffix(".partial")
    temp.write_text(json.dumps(proof,indent=2)+"\n")
    temp.replace(a.receipt)
    print(proof["splits"],proof["bytes"],flush=True)


if __name__=="__main__":
    main()
