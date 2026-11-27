"""Inspect every reachable official PhaseCoder tree for older checkpoint, roster and notebook releases."""
import hashlib
import json
from pathlib import Path
import subprocess

import requests


base=Path(__file__).resolve().parents[1]
source=(base/".artifacts/src/phasecoder").resolve()


def git(*args):
    return subprocess.check_output(["git","-C",str(source),*args])


def run():
    lock=json.loads((base/"locks/sources.json").read_bytes())["phasecoder"]
    assert git("rev-parse","--is-shallow-repository").strip()==b"false"
    refs=git("ls-remote","origin","refs/heads/*","refs/tags/*","refs/pull/*/head").decode().splitlines()
    trees={}
    blobs={}
    for line in git("rev-list","--reverse",lock["commit"]).decode().splitlines():
        entries={}
        for item in git("ls-tree","-r","-z",line).split(b"\0"):
            if not item:
                continue
            meta,name=item.split(b"\t",1)
            entries[name.decode()]=meta.decode().split()[-1]
        notebooks={p:blob for p,blob in entries.items() if p.endswith(".ipynb")}
        for blob in notebooks.values():
            if blob not in blobs:
                raw=git("cat-file","blob",blob)
                cells=json.loads(raw)["cells"]
                bodies=["".join(c["source"]) for c in cells]
                blobs[blob]=dict(sha256=hashlib.sha256(raw).hexdigest(),cells=len(cells),
                    corpus_mentions=[s[:300] for s in bodies if "LOCATA" in s.upper() or "RSL2019" in s.upper()],
                    checkpoint_cells=[s[:300] for s in bodies if "checkpoint" in s.lower()])
        trees[line]=dict(weights={p:b for p,b in entries.items() if p.startswith("checkpoints/")},notebooks=notebooks,
                         evaluation_paths=[p for p in entries if any(k in p.lower() for k in ("locata","rsl2019","1.5m","manifest","mask","eval","small"))])
    raw_lock=json.loads((base/"evidence/inputs/phase-checkpoint-availability.json").read_bytes())
    assert raw_lock["restored_parameters"]==6138437
    all_weights={p for tree in trees.values() for p in tree["weights"]}
    assert all_weights and all(p.startswith("checkpoints/v1/") for p in all_weights)
    external={}
    for name,url in {
        "kaggle":"https://www.kaggle.com/api/v1/models/list?search=PhaseCoder",
        "issues":"https://api.github.com/repos/google-deepmind/phasecoder/issues?state=all&per_page=100",
        "releases":"https://api.github.com/repos/google-deepmind/phasecoder/releases?per_page=100"}.items():
        response=requests.get(url,timeout=25)
        response.raise_for_status()
        value=response.json()
        external[name]=dict(url=url,status=response.status_code,sha256=hashlib.sha256(response.content).hexdigest(),
            total=value["totalResults"] if name=="kaggle" else len(value),
            records=[s.get("html_url") for s in value] if isinstance(value,list) else [x.get("ref") for x in value["models"]])
    receipt=dict(repository=lock["url"],commit=lock["commit"],advertised_refs=refs,trees=trees,notebook_versions=blobs,
                 public_indices=external,restored_parameters=raw_lock["restored_parameters"],
                 scope="Trees reachable at the locked release and the listed public indices. Other distribution channels remain unknown.")
    (base/"evidence/inputs/phase-weights-all-trees.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(len(trees),len(all_weights),{k:v["total"] for k,v in external.items()})


if __name__=="__main__":
    run()
