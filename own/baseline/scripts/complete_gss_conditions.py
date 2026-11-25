"""Complete the fixed LibriCSS GSS comparisons, resuming only from identical signed recognizer inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event

from common.file_hash import sha256_file

AUDIT=Path("results/audit_16")
ORIGINAL=Path("results/reproduction/track_a/gss_gpu_corpus")
MODEL=Path(".runtime/repro16_espnet/from_officials.zip")
MANIFEST=Path("results/manifests/sessions.jsonl")
CONDITIONS={
    "time_switching": (Path(".runtime/audit16_switching"), AUDIT/"switching_asr","switching","time","center"),
    "estimated_tf_switching": (Path(".runtime/audit16_switching_tf"), AUDIT/"switching_tf_asr","switching","estimated-tf","center"),
    "majority": (Path(".runtime/audit16_gss_majority"), AUDIT/"confirm_20261125/gss_framing_rerun/segment_majority_asr",
                 "segment","time","upstream-majority"),
}


def read(path):
    return json.loads(path.read_text())


def complete(root, workers, arms):
    roster=sorted(read(Path("configs/libricss_test_roster.json"))["sessions"])
    if len(roster)!=60 or len(set(roster))!=60 or sha256_file(MODEL)!="a98f8ff5f60540445bea28336e5a77afb6b3bec47e0e07816e089e2203a3717d":
        raise ValueError("Original decoder archive or recording roster changed")
    budget=int(os.environ["BASELINE_TORCH_LIMIT_MIB"])
    allocation=min(4096,(budget-512*workers)//workers)
    if allocation<2304:
        raise RuntimeError("Insufficient shared allocation for requested GPU workers")
    env=dict(os.environ,BASELINE_TORCH_LIMIT_MIB=str(allocation),SLURM_STEP_NUM_TASKS="1",
             TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="1",PYTHONPATH=".runtime/repro16_espnet_deps:.runtime/spatiospectral")
    bootstrap=('import sys,runpy;sys.path.append(".venv/lib/python3.11/site-packages");'
               'runpy.run_module("evaluation.rebuild.libricss_gss_asr",run_name="__main__")')
    for arm in arms:
        (root/arm).mkdir(exist_ok=True)
        (root/"provenance"/arm).mkdir(parents=True,exist_ok=True)
    def process(job):
        arm,sid=job
        gss,old,beam,init,framing=CONDITIONS[arm]
        directory=root/arm
        source=gss/sid
        receipt=source/"receipt.json"
        if not receipt.exists():
            return dict(arm=arm,session=sid,origin="separation pending")
        r=read(receipt)
        if (r["session"]!=sid or r.get("beamformer","segment")!=beam or r.get("initialization","time")!=init
                or r.get("activity_framing","center")!=framing):
            raise ValueError(f"Changed processing recipe for {arm}/{sid}")
        sha=sha256_file(receipt)
        native=read(ORIGINAL/(sid+".json"))
        expected={k:native[k] for k in ("asr_archive_sha256","torch_version","reference_sha256","normalization","configuration")}
        expected.update(session=sid,recognition_device="cuda",gss_receipt_sha256=sha)
        def verify(path):
            row=read(path)
            if any(row[k]!=v for k,v in expected.items()) or len(row["segments"])!=len(r["segments"]):
                raise ValueError(f"Different recognition chain for {arm}/{sid}")
            actual=[(v["speaker"],v["start"]) for v in row["segments"]]
            timeline=[(v["speaker"],v["start"]) for v in sorted(r["segments"],key=lambda v:v["start"])]
            if actual!=timeline:
                raise ValueError(f"Changed acoustic segments for {arm}/{sid}")
        dest=directory/(sid+".json")
        history=old/(sid+".json")
        if dest.exists():
            verify(dest)
            origin="resumed"
        else:
            with TemporaryDirectory(dir=directory) as temp:
                stage=Path(temp)/"prediction.json"
                if history.exists() and sid!=roster[0]:
                    verify(history)
                    shutil.copyfile(history,stage)
                    origin="previous acoustic run"
                else:
                    with (directory/(sid+".log")).open("a") as log:
                        command=[".venv-gpu/bin/python","-u","-m","scripts.capped_torch","-c",bootstrap,
                                 str(MODEL),str(source),str(MANIFEST),".runtime/repro16_espnet/cache",str(stage),"--gpu"]
                        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
                    origin="fresh acoustic inference"
                    if history.exists():
                        verify(history)
                        earlier,current=read(history),read(stage)
                        origin="independent acoustic repeat"
                        comparison=dict(prior_sha256=sha256_file(history),new_sha256=sha256_file(stage),
                                        matching_transcripts=earlier["segments"]==current["segments"],
                                        before_errors=earlier["errors"],after_errors=current["errors"])
                        (root/(arm+"_repeat.json")).write_text(json.dumps(comparison,indent=2))
                verify(stage)
                stage.replace(dest)
        # Complete the original resumable decoder queue without changing any previous result.
        # An admitted older worker for this session may independently finish the same decoding.
        if not history.exists():
            try:
                os.link(dest,history)
            except FileExistsError:
                verify(history)
        item=dict(arm=arm,session=sid,origin=origin,sha256=sha256_file(dest),gss_sha256=sha)
        provenance=root/"provenance"/arm/(sid+".json")
        if provenance.exists():
            earlier=read(provenance)
            if any(item[k]!=earlier[k] for k in ("arm","session","sha256","gss_sha256")):
                raise ValueError(f"Stored acoustic result changed for {arm}/{sid}")
            item=earlier
        else:
            temp=provenance.with_suffix(".tmp")
            temp.write_text(json.dumps(item,indent=2)+"\n")
            temp.replace(provenance)
        print(json.dumps(item),flush=True)
        return item
    stopped=Event()
    def run_job(job):
        if stopped.is_set():
            return
        try:
            return process(job)
        except Exception:
            stopped.set()
            raise
    with ThreadPoolExecutor(max_workers=workers) as pool:
        evidence=list(pool.map(run_job,((arm,sid) for sid in roster for arm in arms)))
    for arm in arms:
        measured=[r for r in evidence if r["arm"]==arm and r["origin"]!="separation pending"]
        if not measured:
            continue
        subprocess.run([sys.executable,"-m","scripts.compare_gss_asr_conditions",str(MANIFEST),str(root/(arm+"_score.json")),
                        "--condition","original",".runtime/repro16_gss_corpus",str(ORIGINAL),"--condition",arm,
                        str(CONDITIONS[arm][0]),str(root/arm)],check=True)
        if len(measured)==len(roster):
            gss,old,beam,init,framing=CONDITIONS[arm]
            target=old.parent/(old.name.removesuffix("_asr")+"_score.json")
            if not target.exists():
                subprocess.run([sys.executable,"-m","scripts.reproduce_libricss_gss","score",str(MANIFEST),
                    "results/rebuild/spatial_paper_libricss",str(gss),str(old),"--recognition-device","cuda",
                    "--beamformer",beam,"--initialization",init,"--activity-framing",framing,"--output",str(target)],check=True)
            corpus=read(target)
            if (not corpus["complete"] or {r["session"]:r["sha256"] for r in corpus["sessions"]}
                    != {sid:sha256_file(old/(sid+".json")) for sid in roster}):
                raise ValueError(f"Original full-corpus output does not identify its native predictions for {arm}")
    (root/"coverage.json").write_text(json.dumps(dict(registered=roster,observations=evidence,workers=workers,
                                      per_worker_torch_budget_MiB=allocation),indent=2))
    if set(arms)==set(CONDITIONS) and all(item["origin"]!="separation pending" for item in evidence):
        # Publish the paired four-system score only after checking every registered waveform.
        with TemporaryDirectory(dir=root) as temp:
            paired=Path(temp)/"all_conditions.json"
            command=[sys.executable,"-m","scripts.compare_gss_asr_conditions",str(MANIFEST),str(paired),
                     "--verify-waveforms","--condition","original",".runtime/repro16_gss_corpus",str(ORIGINAL)]
            for arm,(source,*_) in CONDITIONS.items():
                command.extend(["--condition",arm,str(source),str(root/arm)])
            subprocess.run(command,check=True)
            comparison=read(paired)
            if not comparison["complete"] or set(comparison["per_session"])!=set(roster):
                raise ValueError("Combined score is missing registered recordings")
            final=root/"all_conditions.json"
            if final.exists():
                if read(final)!=comparison:
                    raise ValueError("Previously published combined assessment changed")
            else:
                paired.replace(final)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("--condition",choices=CONDITIONS,nargs="+",default=list(CONDITIONS))
    parser.add_argument("--workers",type=int,choices=(1,2),default=2)
    args=parser.parse_args()
    if len(set(args.condition))!=len(args.condition):
        parser.error("Repeated GSS condition")
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"comparison.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        complete(args.output,args.workers,args.condition)
