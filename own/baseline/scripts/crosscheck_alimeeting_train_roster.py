"""Read the complete independently prepared Lhotse Far training manifest and compare source IDs."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import tempfile

import requests

from common.file_hash import sha256_file

REPO = "yuekai/alimeeting_aishell4_training_whisper_fbank_lhotse"
REV = "ae2e3427660045ff558a9935b3e1176ef1b20963"
FILE = "alimeeting-far_cuts_train.jsonl.gz"


def read_roster():
    catalog = requests.get(f"https://huggingface.co/api/datasets/{REPO}/revision/{REV}",
                           params={"blobs":"true"}, timeout=30)
    catalog.raise_for_status()
    info = catalog.json()
    item, = [x for x in info["siblings"] if x["rfilename"] == FILE]
    if info["sha"] != REV:
        raise ValueError("Remote manifest revision changed")
    counts, augmented = Counter(), Counter()
    with tempfile.TemporaryFile() as f:
        with requests.get(f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{FILE}",
                          stream=True, timeout=(20,90)) as response:
            response.raise_for_status()
            for chunk in response.iter_content(1<<20):
                f.write(chunk)
        size = f.tell()
        f.seek(0)
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
        if size != item["size"] or checksum != item["lfs"]["sha256"]:
            raise ValueError("Remote manifest size or LFS hash differs")
        f.seek(0)
        with gzip.GzipFile(fileobj=f) as z:
            for line in z:
                cut = json.loads(line)
                supervision = {s["recording_id"] for s in cut["supervisions"]}
                if len(supervision) != 1:
                    raise ValueError("Ambiguous recording in independent cut")
                recording, = supervision
                match = re.fullmatch(r"(R\d{4}_M\d{4})(?:_MS\d+)?(?:_sp(0\.9|1\.1))?", recording)
                if match is None or (cut.get("recording") and cut["recording"]["id"] != recording):
                    raise ValueError(f"Unknown independent recording ID {recording}")
                if match[2]:
                    augmented[match[2]] += 1
                else:
                    counts[match[1]] += 1
    if not counts:
        raise ValueError("No unmodified source recording IDs in training manifest")
    return dict(repository=REPO, revision=REV, file=FILE, bytes=size, sha256=checksum,
                unperturbed_cuts=sum(counts.values()), speed_perturbed_cuts=augmented,
                source_sessions=len(counts), cuts_by_session=dict(sorted(counts.items())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--publisher-receipt", type=Path)
    a = p.parse_args()
    report = read_roster()
    if a.publisher_receipt:
        release = json.loads(a.publisher_receipt.read_text())
        published, external = set(release["recordings"]), set(report["cuts_by_session"])
        report.update(publisher_receipt_sha256=sha256_file(a.publisher_receipt), publisher_only=sorted(published-external),
                      cut_manifest_only=sorted(external-published))
    with a.output.open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")
