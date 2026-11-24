"""Compare the publisher's NSF-QA split statistics with all published annotation revisions."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess

import requests

from common.file_hash import sha256_file
from scripts.prepare_dixtral_qa import QAREPO, QA_REV

PAPER = "https://www.isca-archive.org/interspeech_2026/polok26b_interspeech.pdf"
FIELDS = ("entity", "topic", "yes_no", "detail", "emotion", "summaries")


def get(url):
    response = requests.get(url, timeout=45)
    response.raise_for_status()
    return response


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("work", "registered_eval", "output"):
        p.add_argument(key,type=Path)
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    pdf = a.work / "paper.pdf"
    raw = get(PAPER).content
    if pdf.exists() and pdf.read_bytes() != raw:
        raise ValueError("Publisher PDF changed")
    pdf.write_bytes(raw)
    layout = subprocess.check_output(["pdftotext","-layout",pdf,"-"],text=True)
    published = {}
    for line in layout.splitlines():
        cols = line.split()
        if len(cols) >= 7 and cols[0] in ("Train","Dev","Eval") and all(x.replace(",","").isdigit() for x in cols[1:7]):
            published[cols[0].lower()] = dict(zip(FIELDS,(int(x.replace(",","")) for x in cols[1:7]),strict=True))
    if set(published) != {"train","dev","eval"}:
        raise ValueError("Could not identify publisher Table 1")
    api = f"https://huggingface.co/api/datasets/{QAREPO}"
    commits = get(f"{api}/commits/{QA_REV}")
    if "next" in commits.links:
        raise ValueError("Additional history page requires review")
    revisions, blobs, sets = {}, {}, {}
    for rev in commits.json():
        key = rev["id"]
        tree = get(f"{api}/tree/{key}").json()
        if "qa_annotations" not in {r["path"] for r in tree}:
            revisions[key] = {}
            continue
        ann = get(f"{api}/tree/{key}/qa_annotations").json()
        found = {}
        for split in published:
            name = f"qa_annotations/{split}_qa_flat.json"
            entry, = [r for r in ann if r["path"] == name]
            if entry["oid"] not in blobs:
                data = get(f"https://huggingface.co/datasets/{QAREPO}/resolve/{key}/{name}").content
                oid = hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()
                if entry.get("lfs") or len(data) != entry["size"] or oid != entry["oid"]:
                    raise ValueError(f"Remote Git blob differs for {name}")
                records = json.loads(data)
                counts = Counter(row["type"] for row in records)
                delta = {k:counts[k]-v for k,v in published[split].items() if k != "summaries"}
                pairs = {(row["session_id"], row["speaker"]) for row in records}
                sets[oid] = {s for s, _ in pairs}
                blobs[oid] = dict(sha256=hashlib.sha256(data).hexdigest(), records=len(records), counts=counts,
                                  audio_sessions=len(sets[oid]), speaker_session_pairs=len(pairs),
                                  published_counts=published[split], released_minus_paper_question_counts=delta)
                cached = a.work / (oid+".json")
                cached.write_bytes(data)
            found[split] = entry["oid"]
        revisions[key] = found
    active = revisions[QA_REV]
    if sha256_file(a.registered_eval) != blobs[active["eval"]]["sha256"]:
        raise ValueError("Local inference used a different evaluation release")
    overlap = {f"{x}_{y}":sorted(sets[active[x]] & sets[active[y]]) for x,y in (("train","dev"),("train","eval"),("dev","eval"))}
    result = dict(paper=PAPER, paper_sha256=sha256_file(pdf), dataset=QAREPO, pinned_revision=QA_REV,
                  history=revisions, unique_blobs=blobs, published_table_1=published, shared_recording_sessions=overlap,
                  local_eval_sha256=sha256_file(a.registered_eval),
                  scope="Question types in Table 1 are the comparison target. Tone and gender are counted separately in the release. "
                        "Table 4 includes gender but does not report tone. Dataset history is frozen at the registered evaluation revision.")
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
