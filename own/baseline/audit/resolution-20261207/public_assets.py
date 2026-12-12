"""Record published repository metadata without fetching or modifying model weights."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
SOURCE = json.loads((ROOT / "locks/sources.json").read_text())
queries = []
for name in ("spatex", "phasecoder", "lseend", "dicow", "dixtral", "community", "diarizen"):
    repo = SOURCE[name]["url"].removesuffix(".git").split("github.com/")[1]
    for route, kind in (("git/trees/HEAD?recursive=1", "tree"), ("releases?per_page=100", "releases")):
        queries.append((name, kind, f"https://api.github.com/repos/{repo}/{route}"))
for name in ("SPATEX", "phasecoder", "Dixtral"):
    for kind in ("models","datasets"):
        queries.append((name,kind,f"https://huggingface.co/api/{kind}?search={name}&limit=100"))


def fetch(query):
    name, kind, url = query
    row = dict(name=name, kind=kind, url=url)
    try:
        with urlopen(Request(url, headers={"User-Agent":"baseline-asset-verification"}), timeout=14) as response:
            value = json.load(response)
        if kind == "tree":
            paths = [v["path"] for v in value["tree"] if v["type"] == "blob"]
            row.update(revision=value["sha"], truncated=value["truncated"], total=len(paths),
                files=[p for p in paths if any(s in p.lower() for s in
                    ("checkp", ".pt", ".ckpt", "scor", "eval", "adapter", "projector", "manifest", "protocol", "judge", "sft"))])
        elif kind == "releases":
            row["releases"] = [{"tag":v["tag_name"],"assets":[s["name"] for s in v["assets"]]} for v in value]
        else:
            row["results"] = [v["id"] for v in value]
    except OSError as exc:
        row["error"] = str(exc)
    return row


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=4) as workers:
        record = dict(at=datetime.now(timezone.utc).isoformat(), endpoints=list(workers.map(fetch, queries)))
    print(json.dumps(record, indent=2))
