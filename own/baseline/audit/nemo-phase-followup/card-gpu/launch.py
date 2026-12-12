"""Register, dry-check or run the two-installation native Nemotron recovery matrix."""
import argparse
from contextlib import ExitStack
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[2]
REGISTER = HERE/"registration.json"
STACKS = ("cu13","cu12")
COUNTS = {"sdm":16,"ihm":16,"ali-far":20,"ali-near":20,"nsf-sc":160,"nsf-mhm":160}
# FIFO, chunk, right context, update period from the release card (80 ms frames).
LAT = {"30.4":(40,340,40,300),"1.04":(264,9,4,222),"0.64":(264,6,2,222),"0.32":(264,3,1,222)}
SCRIPT = "examples/speaker_tasks/diarization/neural_diarizer/e2e_diarize_speech.py"
MODEL = "models/nemotron/Nemotron-3-Diarization.nemo"
COMMIT = "9b3fd8024303b2605990f4d07b86a43c204e32bb"
SCORER = BASE/"recipes/nemo_score.py"
sys.path.insert(0, str(HERE))
import admission as resources


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    with p.open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def write(path, data):
    path.write_text(json.dumps(data,indent=2)+"\n")


def python(art,stack):
    return art/f"env/nemotron-official-{stack}/bin/python"


def options(lat):
    fifo,chunk,right,update=LAT[lat]
    return ["batch_size=32","collar=0","ignore_overlap=false","precision=bf16","compile_encoder=false",
            "chunk_left_context=0","spkcache_len=264",f"chunk_len={chunk}",f"chunk_right_context={right}",
            f"fifo_len={fifo}",f"spkcache_update_period={update}"]


def history(art,stack,ch,lat):
    name=f"{stack}-{ch}-{lat}"
    if ch=="nsf-mhm":
        folder=f"nemotron-paperfaithful-20261202/card-default-{name}"
    elif ch=="nsf-sc":
        folder=f"nemo-card-card-default-{name}"
    elif name=="cu12-ali-near-30.4":
        folder=f"nemotron-paperfaithful-20261202/trackb-{name}"
    else:
        folder=f"nemo-official-{name}"
    return art/"outputs"/folder


def register(art):
    if REGISTER.exists():
        raise FileExistsError(REGISTER)
    channels,jobs={},[]
    # At registration compare the historical aliases to archive catalog files,
    # including aliases into runtime caches. Only the catalog paths travel.
    hashes={}
    def hashed(p):
        real=p.resolve(strict=True)
        if real not in hashes:
            hashes[real]=sha(real)
        return hashes[real]
    for ch,count in COUNTS.items():
        ami=ch in ("sdm","ihm")
        catalog=("data/ami/manifest.json" if ami else "data/nemotron-eval/"+{
            "ali-near":"ali-mhm.json","nsf-mhm":"mhm.json"}.get(ch,"manifest.json"))
        rows=[]
        for src in read(art/catalog):
            if src.get("channel" if ami else "condition")!=ch:
                continue
            uid=src["session"]
            audio=art/"data/ami"/src["file"]
            ref=Path(src["ref"]) if "ref" in src else art/"src/forced/AMI/test"/(uid+".rttm")
            a,r=hashed(audio),hashed(ref)
            assert a==src["sha256"] and r==src.get("reference_sha256",r)
            rows.append(dict(id=uid,audio=str(audio.relative_to(art)),ref=str(ref.relative_to(art)),
                             audio_sha256=a,ref_sha256=r,offset=0,duration=src["frames"]/16000))
        ids=[r["id"] for r in rows]
        assert len(ids)==len(set(ids))==count
        channels[ch]=dict(catalog=catalog,catalog_sha256=sha(art/catalog),ids_sha256=fingerprint(ids),
                          rows_sha256=fingerprint(rows),rows=rows)
    for stack in STACKS:
        for ch,data in channels.items():
            for lat in LAT:
                folder=history(art,stack,ch,lat)
                source=folder/"audio.jsonl"
                command=read(folder/"command.json")
                assert command[:2]==[str(python(art,stack)),str(art/"src/nemotron"/SCRIPT)]
                assert command[2:4]==["model_path="+str(art/MODEL),"dataset_manifest="+str(source)]
                assert command[-2:]==["out_rttm_dir="+str(folder/"rttm"),"out_preds_tensors="+str(folder/"predictions.pt")]
                params=[v for v in command[4:-2] if v not in ("max_batch_dur=3000","max_batch_dur=3000.0")]
                assert params==options(lat)
                for src,r in zip(map(json.loads,source.read_text().splitlines()),data["rows"],strict=True):
                    audio=Path(src["audio_filepath"])
                    assert audio.name==r["id"]+Path(r["audio"]).suffix and hashed(audio)==r["audio_sha256"]
                    assert src==dict(audio_filepath=str(audio),rttm_filepath=str(art/r["ref"]),offset=r["offset"],
                                     duration=r["duration"],text="-",label="infer")
                jobs.append(dict(stack=stack,channel=ch,latency=lat,source=str(folder.relative_to(art)),
                                 manifest_sha256=sha(source),source_command_sha256=sha(folder/"command.json")))
    document=dict(commit=COMMIT,checkpoint_sha256=read(BASE/"locks/hub.json")["nemotron"]["files"][Path(MODEL).name]["sha256"],
                  script_sha256=sha(art/"src/nemotron"/SCRIPT),scorer_sha256=sha(SCORER),
                  environment_locks={s:sha(BASE/f"locks/environments/nemotron-official-{s}.txt") for s in STACKS},
                  native_feature_budget_seconds=36000,channels=channels,latency_options={l:options(l) for l in LAT},jobs=jobs)
    assert sha(art/MODEL)==document["checkpoint_sha256"]
    write(REGISTER,document)


def clean(gpu=""):
    env={k:os.environ[k] for k in ("HOME","PATH","LANG","LC_ALL","TMPDIR","XDG_CACHE_HOME","MPLCONFIGDIR",
                                   "NUMBA_CACHE_DIR","TORCH_HOME","HF_HOME") if k in os.environ}
    return dict(env,CUDA_VISIBLE_DEVICES=gpu,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="1",
                MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",HF_HUB_DISABLE_TELEMETRY="1")


def check_stage(stage, output, capture, seconds, selector=None, interpreter=None, receipt_file=None):
    scratch = Path(tempfile.gettempdir())
    gpu = resources.gpu_snapshot(selector) if selector is not None else None
    host = resources.host_snapshot(output, scratch, capture, seconds)
    try:
        receipt = resources.admission(stage, host, gpu)
        if interpreter is not None:
            # A busy/undersized device is refused before the CUDA context probe.
            raw = subprocess.check_output([interpreter, "-IB", resources.__file__], env=clean(gpu["uuid"]),
                                          text=True, timeout=60)
            runtime = json.loads(raw)
            # Refresh the device view after the short-lived probe has exited.
            host = resources.host_snapshot(output, scratch, capture, seconds)
            receipt = resources.admission(stage, host, resources.gpu_snapshot(gpu["uuid"]), runtime)
    except resources.Refused as exc:
        if receipt_file:
            write(receipt_file, exc.receipt)
        raise
    if receipt_file:
        write(receipt_file, receipt)
    return receipt


def prepare(art,reg,job,output):
    stack,ch,lat=(job[k] for k in ("stack","channel","latency"))
    name=f"{stack}-{ch}-{lat}"
    folder=output/name
    folder.mkdir()
    with (folder/"audio.jsonl").open("x") as file:
        for row in reg["channels"][ch]["rows"]:
            wav=folder/(row["id"]+Path(row["audio"]).suffix)
            wav.symlink_to(art/row["audio"])
            file.write(json.dumps(dict(audio_filepath=str(wav),offset=row["offset"],duration=row["duration"],
                                       rttm_filepath=str(art/row["ref"]),text="-",label="infer"))+"\n")
    command=[str(python(art,stack)),"-IB",str(art/"src/nemotron"/SCRIPT),"model_path="+json.dumps(str(art/MODEL)),
             "dataset_manifest="+json.dumps(str(folder/"audio.jsonl")),*reg["latency_options"][lat],
             "out_rttm_dir="+json.dumps(str(folder/"rttm")),"out_preds_tensors="+json.dumps(str(folder/"predictions.pt"))]
    write(folder/"command.json",command)
    return name,command


def score_command(interpreter, folder):
    return [interpreter,"-IB",str(SCORER),str(folder)]


def preflight(art, reg, work):
    repo=art/"src/nemotron"
    def git(*args):
        return subprocess.check_output(["git","-C",repo,*args],text=True).strip()
    assert git("rev-parse","HEAD")==reg["commit"]==COMMIT and sha(repo/SCRIPT)==reg["script_sha256"]
    assert git("hash-object",SCRIPT)==git("rev-parse",f"{COMMIT}:{SCRIPT}")
    assert sha(SCORER)==reg["scorer_sha256"] and sha(art/MODEL)==reg["checkpoint_sha256"]
    tree={p[5:]:h.split()[2] for line in git("ls-tree","-r",COMMIT,"nemo/").splitlines()
          for h,p in [line.split("\t")] if not p.endswith("/README.md")}
    assert reg["latency_options"]=={lat:options(lat) for lat in LAT}
    assert [(j["stack"],j["channel"],j["latency"]) for j in reg["jobs"]]==[
        (s,c,l) for s in STACKS for c in COUNTS for l in LAT]
    checked={}
    for ch,data in reg["channels"].items():
        assert sha(art/data["catalog"])==data["catalog_sha256"] and fingerprint(data["rows"])==data["rows_sha256"]
        ids=[r["id"] for r in data["rows"]]
        assert len(ids)==len(set(ids))==COUNTS[ch] and fingerprint(ids)==data["ids_sha256"]
        for row in data["rows"]:
            for k in ("audio","ref"):
                dest=art/row[k]
                if dest not in checked:
                    checked[dest]=sha(dest)
                assert checked[dest]==row[k+"_sha256"],dest
    requests={s:{} for s in STACKS}
    inventory={}
    for job in reg["jobs"]:
        name,cmd=prepare(art,reg,job,work)
        scoring=score_command(cmd[0],work/name)
        requests[job["stack"]][name]=dict(infer=cmd,score=scoring)
        rendered=work/name/"audio.jsonl"
        parsed=list(map(json.loads,rendered.read_text().splitlines()))
        assert all(Path(r["audio_filepath"]).is_file() and Path(r["rttm_filepath"]).is_file() for r in parsed)
        assert fingerprint([Path(r["audio_filepath"]).stem for r in parsed])==reg["channels"][job["channel"]]["ids_sha256"]
        inventory[name]={k:[v.replace(str(work),"{OUTPUT}").replace(str(art),"{ARCHIVE}").replace(str(BASE),"{BASE}")
                            for v in args] for k,args in requests[job["stack"]][name].items()}
    stacks={}
    for stack,cmds in requests.items():
        lock=BASE/f"locks/environments/nemotron-official-{stack}.txt"
        assert sha(lock)==reg["environment_locks"][stack]
        req,res=work/(stack+".json"),work/(stack+"-result.json")
        write(req,dict(lock=str(lock),script=str(repo/SCRIPT),commands=cmds))
        env=clean()
        for k in ("TMPDIR","XDG_CACHE_HOME","MPLCONFIGDIR","NUMBA_CACHE_DIR","TORCH_HOME","HF_HOME"):
            env[k]=str(work/k)
            Path(env[k]).mkdir(exist_ok=True)
        subprocess.run([python(art,stack),"-IB",HERE/"stack_check.py",req,res],cwd=work,env=env,check=True)
        observed=read(res)
        site=Path(observed.pop("site"))
        assert site.resolve().is_relative_to(python(art,stack).parents[1].resolve())
        installed={str(p.relative_to(site)):p for p in site.rglob("*") if p.is_file() and "__pycache__" not in p.parts}
        assert installed.keys()==tree.keys()
        for path,p in installed.items():
            data=p.read_bytes()
            assert hashlib.sha1(b"blob %d\0"%len(data)+data).hexdigest()==tree[path],p
        stacks[stack]=dict(**observed,verified_nemo_files=len(tree),lock_sha256=sha(lock))
    return dict(mode="dry",inference_processes_started=0,conditions=24,commands=len(inventory),score_commands=len(inventory),
                registered_manifest_rows=sum(COUNTS.values()),total_row_evaluations=sum(COUNTS.values())*8,
                verified_asset_paths=len(checked),registration_sha256=sha(REGISTER),
                launcher_sha256=sha(Path(__file__)),validator_sha256=sha(HERE/"stack_check.py"),
                admission_sha256=sha(Path(resources.__file__)),minimum_capacity_bytes=resources.MIN_CAPACITY,
                minimum_free_MiB=resources.MIN_FREE//resources.MIB,
                stacks=stacks,commands_by_case=inventory)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["register","dry","gate","run"])
    p.add_argument("--archive",type=Path,default=BASE/".artifacts")
    p.add_argument("--output",type=Path,help="new results directory for run, or dry receipt file")
    p.add_argument("--gpu",default="0",help="single nvidia-smi device index or UUID")
    p.add_argument("--capture-volume",type=Path,help="existing capture directory (defaults to output filesystem)")
    p.add_argument("--infer-seconds",type=int,default=resources.INFER_SECONDS,help="per-inference capture window and timeout")
    p.add_argument("--score-seconds",type=int,default=resources.SCORE_SECONDS,help="per-score capture window and timeout")
    args=p.parse_args()
    if not __debug__:
        p.error("validation requires assertions (omit -O)")
    if args.mode=="run" and args.output is None:
        p.error("run requires --output NEW_DIRECTORY")
    if min(args.infer_seconds,args.score_seconds)<=0:
        p.error("stage durations must be positive")
    if args.mode in ("gate","run"):
        output=(args.output or Path.cwd()).absolute()
        capture=args.capture_volume.resolve(strict=True) if args.capture_volume else output
        if args.capture_volume and not capture.is_dir():
            p.error("--capture-volume must be an existing directory")
        initial=check_stage("initial",output,capture,args.infer_seconds,args.gpu)
        gpu=initial["hardware"]
        if args.mode=="gate":
            print(json.dumps(initial))
            return
        if os.path.lexists(output):
            raise FileExistsError(output)
    art=args.archive.resolve(strict=True)
    if args.mode=="register":
        register(art)
        return
    reg=read(REGISTER)
    if args.mode=="dry":
        with tempfile.TemporaryDirectory(dir=HERE) as tmp:
            proof=preflight(art,reg,Path(tmp))
        if args.output:
            write(args.output,proof)
        print("Validated 24 native conditions, 48 inference and 48 scoring commands, both locked installations.")
        return
    with ExitStack() as locks:
        fds=[]
        for name in ("large-gpu.lock","dicow-second-gpu.lock"):
            file=locks.enter_context((art/name).open("a"))
            try:
                fcntl.flock(file,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                raise resources.Refused(dict(initial,stage="lock",eligible=False,reasons=["busy GPU lease: "+name]))
            fds.append(file.fileno())
        with tempfile.TemporaryDirectory() as tmp:
            proof=preflight(art,reg,Path(tmp))
        installs={}
        for stack in STACKS:
            installs[stack]=check_stage("locked-"+stack,output,capture,args.infer_seconds,
                                        gpu["uuid"],python(art,stack))
        output.mkdir(parents=True,exist_ok=False)
        write(output/"preflight.json",proof)
        write(output/"gpu.json",dict(initial=initial,locked=installs))
        for job in reg["jobs"]:
            label="-".join(job[k] for k in ("stack","channel","latency"))
            check_stage(label+"/inference",output,capture,args.infer_seconds,gpu["uuid"],
                        python(art,job["stack"]),output/(label+"-admission.json"))
            name,cmd=prepare(art,reg,job,output)
            dest=output/name
            write(dest/"input.json",dict(manifest_sha256=sha(dest/"audio.jsonl"),registered_job=job,
                 ids_sha256=reg["channels"][job["channel"]]["ids_sha256"],registration_sha256=proof["registration_sha256"]))
            with (dest/"inference.log").open("x") as log:
                subprocess.run(cmd,cwd=dest,env=clean(gpu["uuid"]),stdout=log,stderr=subprocess.STDOUT,
                               pass_fds=fds,timeout=args.infer_seconds,check=True)
            assert (dest/"predictions.pt").stat().st_size>0
            ids={r["id"] for r in reg["channels"][job["channel"]]["rows"]}
            assert {p.stem for p in (dest/"rttm").glob("*.rttm")}==ids
            check_stage(name+"/score",dest,capture,args.score_seconds,receipt_file=dest/"score-admission.json")
            with (dest/"score.log").open("x") as log:
                subprocess.run(score_command(cmd[0],dest),cwd=dest,env=clean(),stdout=log,stderr=subprocess.STDOUT,
                               timeout=args.score_seconds,check=True)
            assert read(dest/"score.json")["recordings"]==len(ids)
            print(name,"scored",flush=True)


if __name__=="__main__":
    try:
        main()
    except resources.Refused as error:
        print(json.dumps(error.receipt), flush=True)
        sys.exit(2)
