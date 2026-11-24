"""Test fixed alternate LibriCSS aggregations using a complete independently rescored transcript."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from common.file_hash import sha256_file


def pooled(rows):
    words=sum(r["words"] for r in rows)
    errors=sum(r["errors"] for r in rows)
    return dict(meetings=len(rows), errors=errors, words=words, cpWER_percent=100*errors/words)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scored",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    scored=json.loads(a.scored.read_text())
    rows=scored["sessions"]
    ids=json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"]
    if not scored["complete"] or len(rows)!=60 or {r["session"] for r in rows}!=set(ids):
        raise ValueError("Expected complete original 60-recording LibriCSS results")
    groups=defaultdict(list)
    for row in rows:
        condition,session=row["session"].split("_session")
        groups[condition].append(row)
    if len(groups)!=6 or {len(v) for v in groups.values()}!={10}:
        raise ValueError("Condition roster changed")
    by_condition={k:pooled(v) for k,v in sorted(groups.items())}
    out=dict(source_sha256=sha256_file(a.scored),complete_pooled=pooled(rows),
        mean_of_meeting_percent=mean(100*r["errors"]/r["words"] for r in rows),
        by_overlap=by_condition,mean_of_six_pooled_percent=mean(v["cpWER_percent"] for v in by_condition.values()),
        alternate_libricss_excluding_session0=pooled([r for r in rows if "_session0_" not in r["session"]]),
        paper=6.53,scope="All recorded hypotheses, references, timestamps, and speaker mappings are fixed. The 54-recording LibriCSS convention is a secondary diagnostic.")
    a.output.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()
