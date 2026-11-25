"""Decode publisher and reconstructed streams from the same ten publisher mixtures with a frozen ASR."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch

from baselines.spatialnet.infer_milestone import extract, load
from baselines.spatialnet.system import load_trained
from common.file_hash import sha256_file
from evaluation import libricss_original_asr as native
from experiments.spatialnet_author_demos import ASSET, OUT, inputs, similarity, valid
from experiments.spatialnet_paper_streams import ASSETS, GRID, WEIGHTS, select_energy


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    torch.manual_seed(2026)
    n,m=load(Path(".runtime/audit16_spatial_train/milestone_10110.json"),"cpu")
    old=load_trained(WEIGHTS[10000],"cpu")[0].eval()
    official=json.loads((OUT/"protocol.json").read_text())
    expected=json.loads(Path("results/metrics/libricss_original_asr_test/protocol.json").read_text())
    if ([tuple(expected["selection"][k] for k in ("lmwt","word_insertion_penalty"))]!=GRID
            or sha256_file(OUT/"matched.jsonl")!=official["inputs_sha256"]):
        raise ValueError("Different release trials or decoder settings")
    anchor=[a for a in map(json.loads,(OUT/"matched.jsonl").open()) if a["scope"]=="author_anchor"]
    if {a["example"] for a in anchor}!=set(range(1,11)) or len(anchor)!=10:
        raise ValueError("Incomplete published cohort")
    release=inputs()
    trials={}
    data={}
    for a in anchor:
        i=a["example"]
        src=release[a["key"]]
        def read(name):
            path=ASSET/f"LibriCSS_{i}_{name}.wav"
            if sha256_file(path)!=official["waves"][str(path)]:
                raise ValueError(f"Changed author waveform {path}")
            wave,rate=sf.read(path,dtype="float32")
            if rate!=16000:
                raise ValueError("Unexpected sample rate")
            return wave
        x=read("mix")
        orig,rate=sf.read(src["path"],dtype="float32")
        if (rate!=16000 or sha256_file(src["path"])!=a["raw_source_sha256"]
                or x.shape!=orig.shape or not valid(similarity(orig,x))):
            raise ValueError("Wrong original utterance or channels")
        streams={"raw":x[:,0][None]}
        for size in ("small","large"):
            streams["author_"+size]=np.stack([read(f"{size}_{j}") for j in (0,1)])
        for label,model in [("local_10000",old),("local_10110",n)]:
            streams[label],_=extract(model,x,rate,"cpu")
        actions={}
        for label, pair in streams.items():
            ids=[]
            if pair.shape[-1]!=len(x):
                raise ValueError("Unequal evaluation clocks")
            for j,wave in enumerate(pair):
                uid=f"ex{i}_{label}_{j}"
                data[uid]=wave
                ids.append(uid)
            actions[label]=dict(ids=ids,energy=select_energy(pair)[0] if len(pair)==2 else 0,
                                pcm_sha256=[sha256(data[uid].astype("<f4").tobytes()).hexdigest() for uid in ids])
        trials[i]=dict(reference=src["reference"],split=a["split"],key=a["key"],actions=actions,
                       input_sha256=official["waves"][str(ASSET/f"LibriCSS_{i}_mix.wav")])
        print("separated",i,flush=True)
    with TemporaryDirectory() as tmp, patch.object(native,"GRID",GRID):
        settings,receipt=native.decode([dict(decode_id=uid) for uid in data],ASSETS,Path(tmp)/"asr",device="cpu",
                                       provider=lambda r:data[r["decode_id"]])
        hypotheses=settings[0]["hypotheses"]
        (args.output/"decoder.log").write_bytes((Path(tmp)/"asr"/"decode.log").read_bytes())
    totals=defaultdict(lambda:defaultdict(Counter))
    for r in trials.values():
        for arm,v in r["actions"].items():
            v["transcripts"]=[hypotheses[uid] for uid in v["ids"]]
            v["errors"]=[native.word_error(r["reference"],h) for h in v["transcripts"]]
            totals[r["split"]][arm].update(words=len(r["reference"]),oracle_errors=min(v["errors"]),
                                          energy_errors=v["errors"][v["energy"]],examples=1)
    for arms in totals.values():
        for v in arms.values():
            for selection in ("energy","oracle"):
                v[selection+"_WER"]=100*v[selection+"_errors"]/v["words"]
    result=dict(registered_trials_sha256=official["inputs_sha256"],weights=[sha256_file(WEIGHTS[10000]),m["checkpoint_sha256"]],
                asr=receipt,grid=GRID,by_split=totals,trials=trials,
                scope="Author-selected audio examples; inference on exact publisher mixture, no final author checkpoint.")
    (args.output/"score.json").write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(totals),flush=True)


if __name__=="__main__":
    main()
