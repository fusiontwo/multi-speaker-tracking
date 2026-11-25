"""Combine frozen measurements with condition-specific review decisions; validate evidence identities."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
import json
from pathlib import Path

from common.file_hash import sha256_file

BASE=Path("results/audit_16/confirm_20261125")
MEASUREMENTS=BASE/"measured_conditions.csv"
REVIEW=Path("configs/condition_review.tsv")
DIGEST="a5bb93b707038952cb60ef25f10b6321f9f84da98ce97ded3dc6d414b88e9184"
digest=lru_cache(maxsize=None)(sha256_file)


def offsets(spec):
    for part in spec.split(","):
        a,_,b=part.partition("-")
        yield from range(int(a),int(b or a)+1)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    if digest(MEASUREMENTS)!=DIGEST:
        raise ValueError("Review ranges are bound to a specific immutable input, re-review changed conditions")
    records=list(csv.DictReader(MEASUREMENTS.open()))
    papers=json.loads(Path("docs/reproduction/papers.json").read_text())
    selected={}
    for rule in csv.DictReader(REVIEW.open(),delimiter="\t"):
        for i in offsets(rule["rows"]):
            if i in selected:
                raise ValueError(f"Overlapping decisions for {i}")
            selected[i]=rule
    if selected.keys()!=set(range(len(records))):
        raise ValueError("Missing or invalid condition review")
    output=[]
    assets={}
    sources=BASE/"sources.json"
    assets[str(sources)]=digest(sources)
    for i,r in enumerate(records):
        p=Path(r["evidence"])
        if digest(p)!=r["evidence_sha256"]:
            raise ValueError(f"Changed measurement at {p}")
        rule=selected[i]
        extra=[Path(s) if s.startswith("results/") else BASE/s for s in rule["extra_evidence"].split(",") if s]
        paths=list(dict.fromkeys([p,*extra]))
        for f in paths:
            assets[str(f)]=digest(f)
        comparison=rule["comparison"]
        rounded=""
        numeric="NO_TARGET"
        if r["published"]:
            target=Decimal(r["published"])
            rounded=str(Decimal(r["measured"]).quantize(target,rounding=ROUND_HALF_UP))
            numeric="MATCH" if Decimal(rounded)==target else "MISS"
        if comparison in ("different_condition","stage_only","alternate_scorer"):
            numeric="NOT_COMPARABLE" if r["published"] else "NO_TARGET"
        dataset=rule["dataset"]
        if dataset=="by row":
            cond=r["condition"].lower()
            dataset=next((label for match,label in [("ami-mix","AMI Mix"),("voxconverse","VoxConverse"),
                         ("magicdata","MAGICDATA-RAMC"),("pooled","AMI Mix + VoxConverse")] if match in cond),None)
            if dataset is None:
                raise ValueError(f"No corpus for {cond}")
        verdict={"verified_condition":"RELEASE_CONDITION_REPRODUCED","verified_stage":"FUSION_STAGE_REPRODUCED",
                 "different_condition":"CONDITIONS_DIFFER","alternate_scorer":"ALTERNATE_SCORER",
                 "stage_only":"STORED_OUTPUT_RESCORE","no_target":"NO_PUBLISHED_TARGET",
                 "protocol_unresolved":"PROTOCOL_UNVERIFIED","metric_comparable":"MEASURED_GAP" if numeric=="MISS"
                 else "NUMERIC_MATCH_ONLY"}[comparison]
        if comparison in ("verified_condition","verified_stage") and numeric!="MATCH":
            raise ValueError(f"Verified condition misses numeric gate: {i}")
        paper=papers[r["model"]]
        source=paper["url"]
        if r["model"]=="diarizen" and "v1" in rule["implementation"]:
            source=paper["subtargets"]["v1_score_source"]
        links=" | ".join(map(str,paths))
        weight_index=BASE/"weights_with_ls_domains.json"
        assets[str(weight_index)]=digest(weight_index)
        output.append(dict(model=r["model"],dataset=dataset,condition=r["condition"],metric=r["measured_metric"],
                           measured=r["measured"],published_metric=r["published_metric"],published=r["published"],
                           implementation=rule["implementation"],official_protocol=rule["protocol"],
                           output_determinism=rule["output_determinism"],functional_accuracy=rule["functional_accuracy"],
                           numeric_at_printed_precision=numeric,rounded_measurement=rounded,
                           measured_minus_published=(str(Decimal(r["measured"])-Decimal(r["published"]))
                                if numeric in ("MATCH","MISS") else ""),
                           condition_verdict=verdict,research_use=rule["research_use"],
                           evidence_grade=rule["evidence_grade"],research_decision=rule["research_decision"],
                           measurement_origin=r["measurement_origin"],primary_source=source,
                           implementation_evidence=f"{p} | {weight_index} | {sources}",protocol_evidence=links,
                           determinism_evidence=links if rule["output_determinism"]!="unverified" else "",
                           numeric_evidence=str(p),functional_evidence=links,research_use_evidence=links,evidence=links))
    supplement=Path("configs/condition_review_extra.tsv")
    for r in csv.DictReader(supplement.open(),delimiter="\t"):
        paths=[Path(f) for f in r["evidence"].split("|")]
        proof=paths[0]
        for f in paths:
            assets[str(f)]=digest(f)
        measured=""
        if r["selector"]:
            value=json.loads(proof.read_text())
            for key in r["selector"].split("/"):
                value=value[int(key)] if isinstance(value,list) else value[key]
            if not isinstance(value,(float,int)):
                raise TypeError(f"Expected numeric measurement from {proof}")
            measured=str(value)
        comparison="NO_TARGET" if not r["published"] else "NOT_COMPARABLE"
        rounded=""
        if measured and r["published"] and r["compare"]=="yes":
            target=Decimal(r["published"])
            rounded=str(Decimal(measured).quantize(target,rounding=ROUND_HALF_UP))
            comparison="MATCH" if Decimal(rounded)==target else "MISS"
        if not measured:
            comparison="UNMEASURED"
        links=" | ".join(map(str,paths))
        output.append(dict(model=r["model"],dataset=r["dataset"],condition=r["condition"],metric=r["metric"],
                           measured=measured,published_metric=r["metric"] if r["published"] else "",published=r["published"],
                           implementation=r["implementation"],official_protocol=r["protocol"],
                           output_determinism=r["determinism"],functional_accuracy=r["functional"],
                           numeric_at_printed_precision=comparison,rounded_measurement=rounded,
                           measured_minus_published=(str(Decimal(measured)-Decimal(r["published"]))
                                if comparison in ("MATCH","MISS") else ""),
                           condition_verdict=r["verdict"],research_use=r["use"],measurement_origin=r["origin"],
                           evidence_grade=r["evidence_grade"],research_decision=r["research_decision"],
                           primary_source=(papers["diarizen"]["subtargets"]["mc_paper"]["url"] if r["model"]=="diarizen" and "ChAtt" in r["condition"]
                                           else papers[r["model"]]["url"]),implementation_evidence=links,protocol_evidence=links,
                           determinism_evidence=links if r["determinism"]!="unverified" else "",
                           numeric_evidence=str(proof) if measured else "",functional_evidence=links,
                           research_use_evidence=links,evidence=links))
    if len({r["model"] for r in output})!=16 or any(not r["primary_source"] for r in output):
        raise ValueError("Missing model or publication")
    grades={"PAPER_REPRODUCED","OFFICIAL_INFERENCE","PARTIAL","LOCAL_VALIDATED","FAILED","BLOCKED"}
    roles={"PRIMARY_IN_SCOPE","CONDITIONAL_COMPARATOR","ABLATION_ONLY","DIAGNOSTIC_ONLY","EXCLUDE"}
    if any(r["evidence_grade"] not in grades or r["research_decision"] not in roles for r in output):
        raise ValueError("Every condition requires a separate evidence grade and research decision")
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"conditions.csv").open("x",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]),lineterminator="\n");w.writeheader();w.writerows(output)
    with (args.output/"condition_evidence.json").open("x") as f:
        json.dump(dict(rows=len(output),conditions_csv_sha256=digest(args.output/"conditions.csv"), prior_csv_sha256=DIGEST,
                       review_sha256=digest(REVIEW),supplement_sha256=digest(supplement),evidence=assets),f,indent=2)


if __name__=="__main__":
    main()
