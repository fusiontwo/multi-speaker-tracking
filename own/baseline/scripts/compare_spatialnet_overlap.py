"""Compare Small checkpoint streams on the first three overlapping turns in each OV40 test session."""
import argparse
from collections import Counter
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import soundfile as sf
import torch

from baselines.spatialnet.infer_milestone import extract, load
from baselines.spatialnet.system import load_trained
from common.file_hash import sha256_file
from evaluation import libricss_original_asr as native
from experiments.spatialnet_paper_streams import ASSETS, GRID, WEIGHTS, select_energy
from scripts.verify_public_array import native as align_words


def register():
    corpus = Path("results/manifests/sessions.jsonl")
    inputs = Path("results/metrics/libricss_original_asr_test/inputs.jsonl")
    audio = {r["manifest_utterance_id"]:r for r in map(json.loads, inputs.open())}
    sessions = [s for s in map(json.loads, corpus.open()) if s["dataset"]=="libricss" and s["split"]=="test"
                and s["session"].startswith("overlap_ratio_40.")]
    rows = []
    for session in sorted(sessions, key=lambda s:s["session"]):
        turns = session["utterances"]
        overlap = [u for u in turns if any(u["speaker"]!=v["speaker"] and
                   max(u["start"],v["start"]) < min(u["end"],v["end"]) for v in turns)]
        for u in sorted(overlap, key=lambda u:(u["start"],u["utterance_id"]))[:3]:
            r = audio[u["utterance_id"]]
            if r["session"]!=session["session"] or r["reference"]!=u["text"].upper().split():
                raise ValueError("Different original utterance/annotation")
            rows.append(r)
    if len(sessions)!=9 or len(rows)!=27 or len({r["utterance_id"] for r in rows})!=27:
        raise ValueError("Incomplete OV40 registration")
    return dict(criterion=__doc__,manifest_sha256=sha256_file(corpus),inputs_sha256=sha256_file(inputs),rows=rows)


def run(plan, out):
    torch.manual_seed(2026)
    torch.set_num_threads(2)
    out.mkdir(exist_ok=False)
    registered=json.loads(plan.read_text())
    if registered!=register():
        raise ValueError("Original selection changed")
    streams={}
    records={}
    weights={}
    for label in ("10000","10110"):
        if label=="10000":
            model=load_trained(WEIGHTS[10000],"cpu")[0].eval()
            weights[label]=sha256_file(WEIGHTS[10000])
        else:
            model,info=load(Path(".runtime/audit16_spatial_train/milestone_10110.json"),"cpu")
            weights[label]=info["checkpoint_sha256"]
        for r in registered["rows"]:
            uid=r["utterance_id"]
            x,sr=sf.read(r["path"],always_2d=True,dtype="float32")
            if sha256_file(r["path"])!=r["audio_sha256"] or x.shape!=(r["frames"],7) or sr!=16000:
                raise ValueError(f"Changed raw input {uid}")
            pair,_=extract(model,x,sr,"cpu")
            ids=[f"{uid}_{label}_{i}" for i in range(2)]
            streams.update(zip(ids,pair,strict=True))
            record=records.setdefault(uid,dict(reference=r["reference"],actions={}))
            record["actions"][label]=dict(ids=ids,energy=select_energy(pair)[0])
            print(label,uid,flush=True)
    with TemporaryDirectory() as tmp, patch.object(native,"GRID",GRID):
        decoded,asr=native.decode([dict(decode_id=uid) for uid in streams],ASSETS,Path(tmp)/"asr",
                                  device="cpu",provider=lambda r:streams[r["decode_id"]])
        (out/"decoder.log").write_bytes((Path(tmp)/"asr/decode.log").read_bytes())
        hyps=decoded[0]["hypotheses"]
        refs={key:r["reference"] for r in records.values() for v in r["actions"].values() for key in v["ids"]}
        errs=align_words(refs,hyps,Path(".runtime/audit16_kaldi_gpu/bin/align-text"))
    totals={k:Counter() for k in weights}
    for r in records.values():
        for k,a in r["actions"].items():
            a["hypotheses"]=[hyps[i] for i in a["ids"]]
            a["errors"]=[errs[i][0] for i in a["ids"]]
            totals[k].update(words=len(r["reference"]),oracle_errors=min(a["errors"]),energy_errors=a["errors"][a["energy"]])
    for s in totals.values():
        for mode in ("oracle","energy"):
            s[mode+"_WER"]=100*s[mode+"_errors"]/s["words"]
    (out/"score.json").write_text(json.dumps(dict(plan_sha256=sha256_file(plan),weights=weights,
                                  asr=asr,grid=GRID,totals=totals,records=records),indent=2,allow_nan=False))
    print(totals,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("plan",type=Path)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.output is None:
        with a.plan.open("x") as f:
            json.dump(register(),f,indent=2)
    else:
        run(a.plan,a.output)
