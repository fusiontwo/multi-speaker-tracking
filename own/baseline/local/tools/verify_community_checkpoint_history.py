"""Bind each historical Community-1 benchmark card to the pipeline assets distributed with it."""
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re

import requests

base = Path(__file__).resolve().parents[1]
root = (base / ".artifacts").resolve()
lock = json.loads((base / "locks/hub.json").read_bytes())["community"]
api = "https://huggingface.co/api/models/" + lock["id"]
repo = "https://huggingface.co/" + lock["id"]
cache = root / "docs/community-score-history"
inputs = base / "evidence/inputs"


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def git_blob(raw):
    return hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest()


def get(url, path, headers):
    if not path.exists():
        reply = requests.get(url, headers=headers, timeout=35)
        reply.raise_for_status()
        assert not reply.links.get("next"), url
        tmp = path.with_suffix(".pending")
        tmp.write_bytes(reply.content)
        tmp.replace(path)
    return path.read_bytes()


def scores(raw):
    result = {}
    header = None
    for line in raw.decode().splitlines():
        fields = [word.strip() for word in line.strip().strip("|").split("|")]
        if len(fields) < 3:
            continue
        if "enchmark" in fields[0] or fields[0].lower() == "dataset":
            header = next((i for i, s in enumerate(fields) if "community" in s.lower()
                           or "hf.co/pyannote/speaker-diarization-4.0" in s), None)
        elif header is not None and len(fields)>header and re.fullmatch(r"\d+\.\d+", fields[header]):
            labels = re.findall(r"\[([^\]]+)\]\(([^)]+)\)", fields[0])
            result[fields[0]] = dict(score=float(fields[header]),dataset_links=[url for _, url in labels])
    return result


def main():
    cache.mkdir(exist_ok=True)
    path = Path(os.getenv("HF_HOME", Path.home()/".cache/huggingface"))/"token"
    token = os.getenv("HF_TOKEN") or (path.read_text().strip() if path.is_file() else "")
    headers = {"Authorization": "Bearer " + token} if token else {}
    revisions = json.loads(get(api + "/commits/" + lock["revision"], cache/"commits.json", headers))
    assert revisions[0]["id"] == lock["revision"]
    def check(row):
        rev = row["id"]
        content = get(api+"/tree/"+rev+"?recursive=true&limit=100", cache/(rev+".tree.json"), headers)
        paths = {entry["path"]:entry for entry in json.loads(content) if entry["type"]=="file"}
        files = {}
        for rel in ["config.yaml", *(key for key, f in lock["files"].items() if "sha256" in f)]:
            if rel in paths:
                entry = paths[rel]
                files[rel] = entry.get("lfs",{}).get("oid",entry["oid"])
        dataset_assets = [k for k in paths if k.endswith((".rttm",".uem",".lst",".eval",".csv",".jsonl")) or "ramc" in k.lower()]
        card = b""
        if "README.md" in paths:
            card = get(repo+"/resolve/"+rev+"/README.md",cache/(rev+".md"),headers)
            assert git_blob(card)==paths["README.md"]["oid"]
        return dict(revision=rev,date=row["date"],url=repo+"/tree/"+rev,tree_sha256=sha(content),
                    card_sha256=sha(card) if card else None,files=sorted(paths),assets=files,
                    published_rows=scores(card),reference_files=dataset_assets)
    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(check,revisions))
    current = rows[0]
    assert len(current["published_rows"]) == 12
    for rel, identifier in current["assets"].items():
        raw = (root/"models/community"/rel).read_bytes()
        assert identifier == (sha(raw) if "sha256" in lock["files"][rel] else git_blob(raw))
    dated = [r for r in rows if r["published_rows"]]
    current_values = {k:v["score"] for k,v in current["published_rows"].items()}
    matching = [r for r in dated if {k:v["score"] for k,v in r["published_rows"].items()}==current_values]
    report = dict(repo=repo,revision=lock["revision"],first_scoring_revision=dated[-1]["revision"],
                  first_current_score_revision=matching[-1]["revision"],current_score_revisions=len(matching),
                  scoring_revisions=len(dated),revisions_with_current_assets=sum(r["assets"]==current["assets"] for r in dated),
                  rows=rows)
    (inputs/"community-checkpoint-publication-history.json").write_text(json.dumps(report,indent=2)+"\n")
    for r in rows:
        print(r["revision"][:9],len(r["published_rows"]),r["assets"]==current["assets"],r["reference_files"])


if __name__ == "__main__":
    main()
