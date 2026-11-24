"""Verify DiariZen's Table I metadata against original files and bind the two RAMC reference conventions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

from evaluation.io import digest


def speakers(raw):
    rows=defaultdict(set)
    for line in raw.decode().splitlines():
        if line.strip():
            _,sid,_,_,_,_,_,speaker,*_=line.split()
            rows[sid].add(speaker)
    return rows


def check(root, names):
    doc=Path("docs/reproduction/diarizen_trial_populations.json")
    spec=json.loads(doc.read_text())
    rows={}
    for name in names:
        base=root/name
        roster=json.loads((base/"roster.json").read_text())
        ref=base/"rttm"
        raw=ref.read_bytes()
        gold=speakers(raw)
        if gold.keys()!=set(roster["sessions"]) or digest(ref)!=roster["references"]["rttm"]:
            raise ValueError(f"{name} changed reference or roster")
        if name=="RAMC":
            registry=Path("data_external/magicdata_ramc/metadata/MDT2021S003/SPKINFO.txt")
            checked=Path("results/audit_16/confirm_20261125/ramc_participant_effect.json")
            if digest(registry)!=json.loads(checked.read_text())["speaker_registry_sha256"]:
                raise ValueError("Original speaker registry changed")
            people={line.split("\t")[1] for line in registry.read_text().splitlines()[1:]}
            if set.union(*gold.values())-people!={"G00000000"}:
                raise ValueError("Unrecognized nonparticipant label")
            retained=b"".join(l for l in raw.splitlines(keepends=True) if l.split()[7].decode() in people)
            out=base/"rttm_participants"
            out.write_bytes(retained)
            named=speakers(retained)
            if named.keys()!=gold.keys() or {len(g) for g in named.values()}!={2}:
                raise ValueError("Expected exactly the two participants in each original RAMC recording")
            reference=dict(input_sha256=digest(ref),participant_sha256=digest(out),registry_sha256=digest(registry),
                           original_turns=len(raw.splitlines()),participant_turns=len(retained.splitlines()),
                           original_counts=sorted({len(g) for g in gold.values()}))
            gold=named
        else:
            reference=dict(input_sha256=digest(ref))
        n,lo,hi,hours=spec["published"][name]
        observed=[len(gold),min(map(len,gold.values())),max(map(len,gold.values())),sum(r["frames"] for r in roster["recordings"].values())/57600000]
        rows[name]=dict(observed_recordings_speakers_hours=observed,paper=[n,lo,hi,hours],
                        counts_equal=observed[:3]==[n,lo,hi],hours_equal_at_precision=round(observed[3],1)==hours,
                        roster_sha256=digest(base/"roster.json"),reference=reference)
    return dict(table_I_sha256=digest(doc),datasets=rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("names",nargs="+")
    a=p.parse_args()
    report=check(a.root,a.names)
    a.out.write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:value["observed_recordings_speakers_hours"] for k,value in report["datasets"].items()}))
