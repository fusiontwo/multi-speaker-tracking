"""Cross both raw RPNSD proposal sets with a fixed postprocessing installation on registered AMI inputs."""
import argparse
from collections import Counter
import functools
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import sklearn
from sklearn.cluster import KMeans
import torch

from common.file_hash import sha256_file
from evaluation.io import read_rttm_recording
from evaluation.metrics import diarization


class ProposalReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "numpy._core.numeric" and name == "_frombuffer" and int(np.__version__.split(".")[0]) < 2:
            return super().find_class("numpy.core.numeric", name)
        return super().find_class(module, name)


def run(args):
    from scripts.train_dover_rpn_adaptation import bind_author_code
    from scripts.replay_dover_rpn_ami import postprocess_proposals
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    bind_author_code(args.rpnsd,args.faster,args.out)
    import cluster_nms
    cluster_nms.KMeans=functools.partial(KMeans,n_init=10,algorithm="elkan")
    reference_lines = args.reference.read_text().splitlines(keepends=True)
    ids = {line.split()[1].removesuffix(".Mix-Headset") for line in reference_lines}
    chosen = sorted(args.meetings or ids)
    if len(ids)!=16 or len(chosen)!=len(set(chosen)) or not set(chosen)<=ids:
        raise ValueError("Invalid AMI roster")
    result = dict(complete=len(chosen)==16, reference_sha256=sha256_file(args.reference),
                  postprocess_environment=args.environment,torch=torch.__version__, numpy=np.__version__,
                  sklearn=sklearn.__version__, recordings={})
    for sid in chosen:
        name=sid+".Mix-Headset"
        case_reference = args.out / (sid + ".ref.rttm")
        case_reference.write_text("".join(line for line in reference_lines if line.split()[1]==name))
        ref=read_rttm_recording(case_reference,name)
        gold=[(r["speaker"],r["start"],r["end"]) for r in ref]
        scored=[[0,max(end for _,_,end in gold)]]
        conditions={}
        raw_rows=[]
        inputs=[]
        for label,folder in (("native",args.native),("clean",args.clean)):
            case=folder/sid
            receipt=json.loads((case/"complete.json").read_text())
            path=case/"detections.pkl"
            if (receipt["meeting"]!=sid or receipt["oracle_reference_sha256"]!=result["reference_sha256"] or
                receipt["detections_sha256"]!=sha256_file(path) or receipt["prediction_sha256"]!=sha256_file(case/"filtered.rttm")):
                raise ValueError(f"Unverified original proposals for {case}")
            inputs.append((receipt["original_audio_sha256"], receipt["checkpoint_sha256"],receipt["frames"]))
            with path.open("rb") as stream:
                data=ProposalReader(stream).load()
            if set(data)!={sid} or data[sid].shape!=(receipt["proposals"],131) or not np.isfinite(data[sid]).all():
                raise ValueError(f"Invalid raw proposal tensor {case}")
            raw_rows.append([hashlib.sha256(row).digest() for row in np.ascontiguousarray(data[sid])])
            dest=args.out/sid/label
            dest.mkdir(parents=True)
            _,filtered=postprocess_proposals(cluster_nms,sid,data,gold,dest)
            if label==args.environment and filtered.read_bytes()!=(case/"filtered.rttm").read_bytes():
                raise ValueError(f"Same-installation replay does not recover its own original output for {sid}")
            m=diarization(ref,read_rttm_recording(filtered,name),scored)
            conditions[label]=dict(proposals=len(raw_rows[-1]),proposal_sha256=receipt["detections_sha256"],
                                   prediction_sha256=sha256_file(filtered),
                                   errors={k:m[k] for k in ("reference_speaker_seconds","miss_seconds","false_alarm_seconds","confusion_seconds")})
        if inputs[0]!=inputs[1]:
            raise ValueError(f"Two systems did not use identical inputs for {sid}")
        first,second=raw_rows
        result["recordings"][sid]=dict(conditions=conditions,audio_sha256=inputs[0][0],checkpoint_sha256=inputs[0][1],
            frames=inputs[0][2],ordered_equal_proposals=sum(a==b for a,b in zip(first,second)),
            unordered_exactly_equal_proposals=sum((Counter(first)&Counter(second)).values()))
        print(sid,conditions["native"]["prediction_sha256"],conditions["clean"]["prediction_sha256"],flush=True)
    for label in ("native","clean"):
        cases=[r["conditions"][label]["errors"] for r in result["recordings"].values()]
        err=sum(m[k] for m in cases for k in ("miss_seconds","false_alarm_seconds","confusion_seconds"))
        result[label+"_proposals_DER_percent"]=100*err/sum(m["reference_speaker_seconds"] for m in cases)
    (args.out/"score.json").write_text(json.dumps(result,indent=2)+"\n")


def compare(args):
    reports=[json.loads((d/"score.json").read_text()) for d in (args.native,args.clean)]
    first,second=reports
    if (first["postprocess_environment"]!="native" or second["postprocess_environment"]!="clean"
            or first["reference_sha256"]!=second["reference_sha256"] or first["recordings"].keys()!=second["recordings"].keys()):
        raise ValueError("Crossed experiments have different inputs or independent installation labels")
    rows={}
    for sid,meeting in first["recordings"].items():
        repeated=second["recordings"][sid]
        if any(meeting[k]!=repeated[k] for k in ("audio_sha256","checkpoint_sha256","frames","ordered_equal_proposals","unordered_exactly_equal_proposals")):
            raise ValueError(f"Different acoustic experiment at {sid}")
        entries=[]
        for folder,meta in zip((args.native,args.clean),reports):
            for label in ("native","clean"):
                path=folder/sid/label/"filtered.rttm"
                condition=meta["recordings"][sid]["conditions"][label]
                if sha256_file(path)!=condition["prediction_sha256"]:
                    raise ValueError(f"Changed RTTM {path}")
                entries.append(path.read_bytes().splitlines())
        rows[sid]=dict(native_proposals=meeting["conditions"]["native"]["proposals"],
            clean_proposals=meeting["conditions"]["clean"]["proposals"], raw_rows_equal_in_order=meeting["ordered_equal_proposals"],
            raw_rows_equal_unordered=meeting["unordered_exactly_equal_proposals"],
            all_four_RTTMs_byte_identical=all(lines==entries[0] for lines in entries),
            all_four_RTTMs_same_turns=all(sorted(lines)==sorted(entries[0]) for lines in entries),
            same_turns_across_installations_for_fixed_proposals={
                label:sorted(entries[i])==sorted(entries[i+2]) for i,label in enumerate(("native","clean"))},
            same_installation_across_proposal_sets=[entries[0]==entries[1],entries[2]==entries[3]])
    result=dict(complete=first["complete"] and second["complete"], recordings=rows,
        score_files_sha256=[sha256_file(d/"score.json") for d in (args.native,args.clean)],
        pooled_DER_percent_by_postprocess_and_proposal={r["postprocess_environment"]:{k:r[k+"_proposals_DER_percent"]
            for k in ("native","clean")} for r in reports})
    args.out.write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    replay=sub.add_parser("replay")
    for key in ("rpnsd","faster","reference","native","clean","out"):
        replay.add_argument(key,type=Path)
    replay.add_argument("--environment",choices=("native","clean"),required=True)
    replay.add_argument("--meetings",nargs="+",help="Explicit incomplete diagnostic subset; default requires all 16.")
    combined=sub.add_parser("compare")
    for key in ("native","clean","out"):
        combined.add_argument(key,type=Path)
    args=p.parse_args()
    (run if args.action=="replay" else compare)(args)
