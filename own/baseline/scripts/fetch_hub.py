"""Fetch files at locked Hub revisions and verify LFS sha256 / Git blob IDs."""
import argparse, concurrent.futures, hashlib, json, os
from pathlib import Path
import requests
from urllib.parse import quote

def fetch(spec, root):
    token = os.getenv("HF_TOKEN")
    token_file = Path(os.getenv("HF_TOKEN_PATH", Path.home()/".cache/huggingface/token"))
    if not token and token_file.is_file():
        token = token_file.read_text().strip()
    headers = {"Authorization": "Bearer " + token} if token else {}
    base = root / "assets" / spec["id"]
    base.mkdir(parents=True, exist_ok=True)
    results = []
    for f in spec["files"]:
        name = f['path']
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/{quote(name)}"
        path = base / name
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(path.suffix + ".partial")
        try:
            if not path.exists():
                with requests.get(url, headers=headers, stream=True, timeout=(15,120)) as r:
                    if not r.ok: raise ValueError(f"Hub HTTP {r.status_code} {r.headers.get('x-error-code','')}")
                    with temp.open("wb") as out:
                        for block in r.iter_content(4<<20): out.write(block)
                current = temp
            else: current = path
            size = current.stat().st_size
            h = hashlib.sha256()
            git = hashlib.sha1(f"blob {size}\0".encode())
            with current.open("rb") as src:
                while block := src.read(4<<20):
                    h.update(block)
                    git.update(block)
            actual = h.hexdigest()
            if size != f['size'] or (actual if f.get('sha256') else git.hexdigest()) != (f.get('sha256') or f['blob']):
                raise ValueError("publisher digest or size mismatch")
            if current == temp: temp.replace(path)
            results.append({"file":name,"sha256":actual,"bytes":size})
            print(spec['id'],name,'verified',flush=True)
        except (OSError,requests.RequestException,ValueError) as exc:
            results.append({"file":name,"error":str(exc) if isinstance(exc,ValueError) else type(exc).__name__})
            print(spec['id'],name,results[-1]['error'],flush=True)
    (root/"evidence").mkdir(exist_ok=True)
    (root/"evidence"/(spec['id']+"-files.json")).write_text(json.dumps(results,indent=2)+"\n")
    return all("sha256" in row for row in results)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("models",nargs="*")
    args=p.parse_args()
    locks=json.loads((Path(__file__).resolve().parents[1]/"locks/hub.json").read_text())
    chosen=[s for s in locks if not args.models or s['id'] in args.models]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        raise SystemExit(0 if all(list(pool.map(lambda s:fetch(s,args.store),chosen))) else 1)
