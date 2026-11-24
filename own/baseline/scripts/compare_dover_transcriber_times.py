"""Recover AMI transcriber segment times and speaker identities from the original NXT archive."""
import argparse
from collections import Counter
from decimal import Decimal
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

from common.file_hash import sha256_file
from scripts.prepare_dover_original_ami import normalized_rttm


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("archive","split_manifest","reference","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    splits = json.loads(a.split_manifest.read_text())["splits"]
    eligible = {s for split in splits.values() for s in split["annotated"]}
    rows = Counter()
    skipped = Counter()
    with ZipFile(a.archive) as z:
        names = z.namelist()
        meetings = next(f for f in names if f.endswith("corpusResources/meetings.xml"))
        ids = {m.get("observation"):{sp.get("nxt_agent"):sp.get("global_name") for sp in m.findall("speaker")}
               for m in ET.fromstring(z.read(meetings)).findall("meeting")}
        for name in sorted(names):
            if "/segments/" not in "/"+name or not name.endswith(".segments.xml"):
                continue
            sid,agent,*_ = Path(name).name.split(".")
            if sid not in eligible:
                continue
            for seg in ET.fromstring(z.read(name)).findall("segment"):
                if not seg.get("transcriber_start") or not seg.get("transcriber_end"):
                    skipped["missing_transcriber_time"] += 1
                    continue
                start,end = (Decimal(seg.get(k)) for k in ("transcriber_start","transcriber_end"))
                if end<=start:
                    skipped["nonpositive_duration"] += 1
                    continue
                speaker = ids[sid][agent]
                if not speaker:
                    raise ValueError(f"Missing NXT speaker identity for {sid},{agent}")
                rows[sid,speaker,start,end-start] += 1
    if {r[0] for r in rows} != eligible:
        raise ValueError("Incomplete native annotation roster")
    files = {}
    for key, split in splits.items():
        keep = set(split["annotated"])
        part = sorted((row for row in rows.elements() if row[0] in keep), key=lambda v:(v[0],v[2],v[1],v[3]))
        path = a.output/(key+".rttm")
        with path.open("w") as f:
            for sid,who,begin,duration in part:
                print(f"SPEAKER {sid} 1 {begin} {duration} <NA> <NA> {who} <NA> <NA>", file=f)
        files[key] = dict(sessions=len(keep),rows=len(part),sha256=sha256_file(path))
    release = normalized_rttm(a.reference)
    ours = normalized_rttm(a.output/"eval.rttm")
    details = {}
    for sid in sorted({k[0] for k in release}):
        x = Counter({k:v for k,v in release.items() if k[0]==sid})
        y = Counter({k:v for k,v in ours.items() if k[0]==sid})
        details[sid] = dict(author=sum(x.values()), reconstructed=sum(y.values()), exact=sum((x&y).values()))
    result = dict(source="https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip",
        archive_sha256=sha256_file(a.archive), reference_sha256=sha256_file(a.reference), splits=files,
        skipped=skipped, matching="exact multiset of meeting, global speaker, decimal onset and duration",
        author=sum(release.values()), reconstructed=sum(ours.values()), exact=sum((release&ours).values()),
        missing=sum((release-ours).values()), additional=sum((ours-release).values()), per_meeting=details)
    (a.output/"comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print({k:result[k] for k in ("author","reconstructed","exact","missing","additional")})


if __name__ == "__main__":
    main()
