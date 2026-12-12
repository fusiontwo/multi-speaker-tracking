"""Install the pinned SGLang collaboration scorer and Whisper feature comparison source."""
import hashlib
import json
from pathlib import Path
import requests

base=Path(__file__).resolve().parents[1]
lock=json.loads((base/'locks/moss-scorer.json').read_text())
dest=(base/'.artifacts').resolve()/'src/sglang-eval'
for name,sha in lock['files'].items():
    p=dest/name
    if not p.exists():
        u=f"https://raw.githubusercontent.com/sgl-project/sglang-omni/{lock['revision']}/{name}"
        response=requests.get(u,timeout=30)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest()!=sha:raise ValueError(name)
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(response.content)
    if hashlib.sha256(p.read_bytes()).hexdigest()!=sha:raise ValueError(p)
    print(sha,name)
