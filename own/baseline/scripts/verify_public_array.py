"""Verify paired candidate waveforms/words, native per-token alignments and standalone policy cost."""
import argparse
from collections import Counter, defaultdict
import csv
from itertools import combinations
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from common.file_hash import sha256_file
from evaluation.public_array import tokens, validate


def native(reference,hypothesis,binary):
    with TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for name,rows in (("ref",reference),("hyp",hypothesis)):
            with (tmp/name).open("w") as f:
                for key,words in rows.items():
                    print(key,*words,file=f)
        target=tmp/"ali"
        subprocess.run([binary,"ark:"+str(tmp/"ref"),"ark:"+str(tmp/"hyp"),"ark,t:"+str(target)],check=True)
        rows={}
        for line in target.read_text().splitlines():
            uid,*cols=line.split()
            if uid in rows or cols[2::3]!=[";"]*len(cols[2::3]):
                raise ValueError("Bad native alignment")
            pos=0; hits=set(); errors=0
            for a,b in zip(cols[::3],cols[1::3],strict=True):
                if a!="<eps>":
                    if a==b:
                        hits.add(pos)
                    pos+=1
                errors+=a!=b
            if pos!=len(reference[uid]):
                raise ValueError("Native reference length mismatch")
            rows[uid]=(errors,hits)
    if rows.keys()!=reference.keys():
        raise ValueError("Native scoring coverage differs")
    return rows


def verify(directory,manifest,binary):
    plan=json.loads(manifest.read_text())
    validate(plan)
    pairs=[",".join(map(str,g)) for g in combinations(range(plan["channels"]),plan["subset_size"])]
    logs=[]
    total_ref={}; total_hyp={}; ids={}
    assets={}
    def read(path):
        assets[str(path)]=sha256_file(path)
        return json.loads(path.read_text())
    for name in ("forward","reverse"):
        root=directory/name
        observation={}
        meta=read(root/"backend.json")
        if meta["manifest_sha256"]!=sha256_file(manifest):
            raise ValueError("Different registered inputs")
        path=root/"outputs.jsonl"
        summary=read(root/"score.json")
        assets[str(path)]=sha256_file(path)
        if assets[str(path)]!=summary["outputs_sha256"]:
            raise ValueError("Changed raw predictions")
        rows=list(map(json.loads,path.open()))
        for split in ("dev","test"):
            ordered=[r["id"] for r in plan["rows"] if r["split"]==split]
            if [r["id"] for r in rows if r["split"]==split]!=(ordered if name=="forward" else ordered[::-1]):
                raise ValueError("Wrong acoustic execution order")
        for r in rows:
            views=r["views"]
            if set(views)!=set(pairs if r["split"]=="dev" else [*pairs,"full"]):
                raise ValueError("Incomplete candidate search")
            observation[r["id"]]={k:(v["lags"],v["pcm_sha256"],v["text"]) for k,v in views.items()}
        logs.append((meta,summary,observation))
    first,repeat=logs
    pin=read(Path("configs/public_array_backend.json"))
    if (any(first[0][k]!=repeat[0][k] for k in ("model_files","versions","native_library_sha256","gcc_sha256"))
            or first[0]["model_files"]!=pin["model_files"] or first[0]["gcc_sha256"]!=pin["gcc_sha256"]
            or first[2]!=repeat[2] or first[1]["per_speaker"]!=repeat[1]["per_speaker"]):
        raise ValueError("Separate acoustic runs disagree")
    for i,r in enumerate(plan["rows"]):
        for k,v in first[2][r["id"]].items():
            key=f"u{i}_{k}"
            ids[r["id"],k]=key
            total_ref[key]=tokens(r["reference"])
            total_hyp[key]=tokens(v[2])
    aligned=native(total_ref,total_hyp,binary)
    natives={p:sum(aligned[ids[r["id"],p]][0] for r in plan["rows"] if r["split"]=="dev") for p in pairs}
    dev=read(directory/"forward/development_selection.json")
    fixed=min(pairs,key=natives.__getitem__)
    if natives!=dev["errors"] or fixed!=first[1]["fixed"] or fixed!=repeat[1]["fixed"]:
        raise ValueError("Native development search disagrees")
    arms={}
    for name,arm in (("full","Full-channel"),("fixed","Best Fixed Subset"),("oracle","Dynamic Oracle")):
        run=directory/("isolated_"+name)
        info=read(run/"timing.json")
        separate=read(run/"backend.json")
        if any(separate[k]!=first[0][k] for k in ("model_files","versions","native_library_sha256","gcc_sha256","manifest_sha256")):
            raise ValueError("Changed policy-only backend")
        by_spk=defaultdict(Counter)
        cases={r["id"]:r for r in plan["rows"] if r["split"]=="test"}
        if info["trials"].keys()!=cases.keys():
            raise ValueError("Incomplete timed policy")
        for uid,r in cases.items():
            t=info["trials"][uid]
            expected=min(pairs,key=lambda k:aligned[ids[uid,k]][0]) if name=="oracle" else ("full" if name=="full" else fixed)
            if t["choice"]!=expected or set(t["views"])!=set(pairs if name=="oracle" else [expected]):
                raise ValueError("Wrong paid candidates or selection")
            if any((v["lags"],v["pcm_sha256"],v["text"])!=first[2][uid][k] for k,v in t["views"].items()):
                raise ValueError("Isolated acoustic replay differs")
            e,hits=aligned[ids[uid,expected]]
            gold=aligned[ids[uid,"full"]][1]
            by_spk[r["speaker"]].update(words=len(tokens(r["reference"])),errors=e,full_correct=len(gold),
                    recovered=len(hits-gold),damaged=len(gold-hits),wall_s=t["wall_s"],candidates=len(t["views"]),
                    input_s=r["frames"]/plan["sample_rate"])
        for spk,v in by_spk.items():
            registered=first[1]["per_speaker"][arm][spk]
            if any(registered[k]!=v[k] for k in ("errors","words")):
                raise ValueError("Native and token scorer WER differ")
            v["RTF"]=v["wall_s"]/v["input_s"]
        duration=sum(c["input_s"] for c in by_spk.values())
        c=first[1]["metrics"][arm]
        arms[arm]=dict(metrics=c,per_speaker=first[1]["per_speaker"][arm],
                 kaldi_recovered=sum(s["recovered"] for s in by_spk.values()),
                 kaldi_damaged=sum(s["damaged"] for s in by_spk.values()), native_by_speaker=by_spk,
                 actual_warm_wall_s=info["warm_wall_s"],actual_warm_cpu_s=info["warm_cpu_s"],input_s=duration,
                 warm_RTF=info["warm_wall_s"]/duration,model_load_wall_s=info["load_wall_s"],
                 peak_RSS_KiB=info["peak_RSS_KiB"],candidates=sum(s["candidates"] for s in by_spk.values()))
    return dict(dataset=plan["dataset"],scope=plan["scope"],fixed=fixed,compared_candidates=len(aligned),
                native_align_text_sha256=sha256_file(binary),development_selection_cost_s=dev["search_wall_s"],
                arms=arms,assets=assets, note="Native Kaldi and RapidFuzz may assign equal-cost edits to different repeated tokens.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("directory","manifest","binary","output"):
        p.add_argument(arg,type=Path)
    p.add_argument("--speaker-csv",type=Path)
    a=p.parse_args()
    result=verify(a.directory,a.manifest,a.binary)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
    if a.speaker_csv:
        with a.speaker_csv.open("x",newline="") as f:
            writer=None
            for arm,data in result["arms"].items():
                for speaker,counts in sorted(data["per_speaker"].items()):
                    timed=data["native_by_speaker"][speaker]
                    row=dict(arm=arm,speaker=speaker,**counts,kaldi_recovered=timed["recovered"],
                        kaldi_damaged=timed["damaged"],actual_wall_s=timed["wall_s"],
                        audio_s=timed["input_s"],RTF=timed["RTF"],candidates=timed["candidates"])
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(row),lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
    print(result["compared_candidates"],result["fixed"])
