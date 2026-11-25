"""Pair frozen Small checkpoints on identical decoded utterances and verify raw two-stream Kaldi errors."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from common.file_hash import sha256_file
from scripts.verify_spatialnet_table_vii import native_errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--batches",type=int,required=True)
    args = parser.parse_args()
    olddir=Path("results/metrics/final_implementation_audit")
    newdir=Path("results/audit_16/spatialnet_10110")
    inp=Path("results/metrics/libricss_original_asr_test/inputs.jsonl")
    proto=Path("results/metrics/libricss_original_asr_test/protocol.json")
    index=json.loads((olddir/"spatial_test.json").read_text())
    oldproof=Path("results/audit_16/confirm_20261125/spatialnet_table_vii/score.json")
    oldscores=json.loads(oldproof.read_text())
    oldtsv=oldproof.with_name("per_utterance.tsv")
    milestone=Path("results/audit_16/spatialnet_training/milestone_10110.json")
    m=json.loads(milestone.read_text())
    binary=Path(".runtime/audit16_kaldi_gpu/bin/align-text")
    if (not 0<args.batches<=40 or sha256_file(inp)!=oldscores["input_sha256"]
            or sha256_file(oldtsv)!=oldscores["per_utterance_sha256"]
            or sha256_file(binary)!=oldscores["align_text_sha256"]
            or sha256_file(m["checkpoint"])!=m["checkpoint_sha256"]):
        raise ValueError("Unverified weights, inputs or scorer")
    oldrows={r["utterance"]:r for r in csv.DictReader(oldtsv.open(),delimiter="\t")}
    inputs=list(map(json.loads,inp.open()))
    sig=("configuration","source_hashes","binaries","assets","seed","device","batch_size","source_commit","worker_sha256")
    records={}
    files={}
    for n in range(args.batches):
        name=f"{112*n:04d}.json"
        a,b=olddir/"spatialnet"/name,newdir/name
        first,second=[json.loads(p.read_text()) for p in (a,b)]
        if (sha256_file(a)!=index["batch_files"][name] or first["key"]["weight"]!=oldscores["checkpoint_sha256"]
                or second["key"]["weight"]!=m["checkpoint_sha256"] or second["key"]["milestone"]!=sha256_file(milestone)
                or first["key"]["plan"]!=second["key"]["plan"] or any(first["asr"][k]!=second["asr"][k] for k in sig)):
            raise ValueError(f"Different protocol for {name}")
        files[name]=[sha256_file(p) for p in (a,b)]
        for r,s,t in zip(inputs[112*n:112*(n+1)],first["rows"],second["rows"],strict=True):
            uid=r["utterance_id"]
            if (uid in records or any(v["uid"]!=uid or v["source_sha256"]!=r["audio_sha256"] for v in (s,t))
                    or any(len(v["hypotheses"])!=2 or v["slot"]!=max(range(2),key=v["energy"].__getitem__) for v in(s,t))):
                raise ValueError(f"Input or stream order mismatch in {uid}")
            records[uid]=(r,s,t)
    with TemporaryDirectory() as tmp:
        work=Path(tmp)
        with (work/"reference").open("w") as f:
            for uid,(r,_,_) in records.items():
                print(uid,*r["reference"],file=f)
        errors={}
        for model in (1,2):
            for slot in (0,1):
                key=f"{model}_{slot}"
                with (work/key).open("w") as f:
                    for uid,row in records.items():
                        print(uid,*row[model]["hypotheses"][slot],file=f)
                errors[model,slot]=native_errors(binary,work,key)
    groups=defaultdict(Counter)
    for uid,(r,s,t) in records.items():
        counts=Counter(utterances=1,words=len(r["reference"]))
        for i,row in enumerate((s,t),1):
            distances=[errors[i,j][uid][1] for j in range(2)]
            if (any(errors[i,j][uid][0]!=counts["words"] for j in range(2))
                    or (i==1 and distances!=[int(oldrows[uid][f"stream{j}_errors"]) for j in range(2)])):
                raise ValueError("Different native baseline alignment")
            label=("before","after")[i-1]
            counts[label+"_oracle_errors"]=min(distances)
            counts[label+"_energy_errors"]=distances[row["slot"]]
        groups[r["session"].split("_session")[0]].update(counts)
        groups["all_paired"].update(counts)
    for g in groups.values():
        for label in ("before","after"):
            for selector in ("oracle","energy"):
                g[label+"_"+selector+"_WER"]=100*g[label+"_"+selector+"_errors"]/g["words"]
    result=dict(complete=len(records)==4479,expected=4479, paired=len(records),
                batches=files, new_checkpoint=m["checkpoint_sha256"], previous_checkpoint=oldscores["checkpoint_sha256"],
                asr_protocol=json.loads(proto.read_text())["selection"],asr_protocol_sha256=sha256_file(proto),
                source_test_sha256=sha256_file(inp), old_table_sha256=sha256_file(oldtsv), align_text_sha256=sha256_file(binary),
                scope="Prefix of original decode batches; no checkpoint selection on test.",groups=groups)
    with args.output.open("x") as f:
        json.dump(result,f,indent=2)
    print(groups["all_paired"])


if __name__=="__main__":
    main()
