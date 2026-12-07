"""Prepare the complete LOCATA Task 2 dev recording 1 and exercise the public CLI with measured array geometry."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

here = Path(__file__).resolve().parent
root = here.parents[1]
art = (root / ".artifacts").resolve()
data = art / "data/locata"
folder = art / "outputs/locata-research-cli-20261207"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare():
    import numpy as np
    src = data / "dev/task2/recording1/benchmark2"
    wave = src / "audio_array_benchmark2.wav"
    pose = src / "position_array_benchmark2.txt"
    index = {r["file"]:r["sha256"] for r in json.loads((data/"manifest.json").read_bytes())}
    for p in (pose,wave):
        assert digest(p) == index[str(p.relative_to(data))]
    pose_rows = np.genfromtxt(pose, names=True)
    origin = np.column_stack([pose_rows[k] for k in "xyz"])
    rotation = np.stack([pose_rows[f"rotation_{i}{j}"] for i in range(1,4) for j in range(1,4)],axis=-1).reshape(-1,3,3)
    world = np.stack([np.column_stack([pose_rows[f"mic{i}_{k}"] for k in "xyz"]) for i in range(1,9)],axis=1)
    local = np.einsum("tji,tmj->tmi",rotation,world-origin[:,None])
    valid = local[np.isfinite(local).all(axis=(1,2))]
    coords = np.median(valid,axis=0)
    np.testing.assert_allclose(valid,np.broadcast_to(coords,valid.shape),rtol=0,atol=1e-9)
    folder.mkdir(parents=True,exist_ok=True)
    (folder/"geometry.json").write_text(json.dumps(dict(mic_xyz=coords.tolist())))
    inputs = {}
    for n in (1,4,8):
        mapping = "|".join(f"c{i}=c{i}" for i in range(n))
        for rate in (8000,16000):
            if n==4 and rate!=8000:continue
            path = folder / f"{n}-{rate}" / "locata-task2-dev1.wav"
            path.parent.mkdir(exist_ok=True)
            cmd = ["ffmpeg","-nostdin","-loglevel","error","-i",str(wave),"-af",
                   f"pan={n}c|{mapping},aresample={rate}:resampler=soxr","-c:a","pcm_f32le",
                   "-f","wav",str(path.with_suffix(".pending"))]
            if not path.exists():
                subprocess.run(cmd,check=True)
                path.with_suffix(".pending").replace(path)
            inputs[str(path)] = dict(command=cmd,sha256=digest(path))
    (here/"locata-cli-input.json").write_text(json.dumps(dict(recording=str(wave.relative_to(data)),
        source_sha256=digest(wave),pose_sha256=digest(pose),physical_channels=list(range(1,9)),
        local_xyz_m=coords.tolist(),inputs=inputs),indent=1)+"\n")


def execute(model):
    n = {"spatex":4,"phasecoder":8}.get(model,1)
    rate = 8000 if model in ("spatex","lseend") else 16000
    path = folder / f"{n}-{rate}" / "locata-task2-dev1.wav"
    assert digest(path) == json.loads((here/"locata-cli-input.json").read_bytes())["inputs"][str(path)]["sha256"]
    ext = dict(spatex="wav",phasecoder="csv",dicow="json",dixtral="json").get(model,"rttm")
    out = folder / f"{model}.{ext}"
    opts = []
    if n > 1:
        geometry = folder/f"geometry-{n}.json"
        xyz = json.loads((folder/"geometry.json").read_bytes())["mic_xyz"]
        geometry.write_text(json.dumps(dict(mic_xyz=xyz[:n])))
        opts = ["--geometry", str(geometry), *(["--gain","raw"] if model=="phasecoder" else ["--azimuth","0"])]
    if model == "spatex":
        opts += ["--attention-groups","4"]
    if model in ("dicow","dixtral"):
        activity = folder/"community.rttm"
        if not activity.read_text().strip():
            raise ValueError("The estimated RTTM contains no turns for ASR")
        opts = ["--activity-rttm",str(activity),"--conditioning","estimated"]
    if model == "nemotron":
        opts=["--latency","0.32"]
    cmd = [sys.executable,"-B","-m","research_baseline.inference",model,str(path),str(out),*opts]
    receipt = here/"locata-cli"/(model+".json")
    receipt.parent.mkdir(exist_ok=True)
    if receipt.exists():
        assert json.loads(receipt.read_bytes())["output_sha256"] == digest(out)
        return
    start=time.monotonic()
    with (folder/(model+".log")).open("w") as log:
        subprocess.run(["/usr/bin/time","-f","%M","-o",str(folder/(model+".rss")),*cmd],
                       cwd=root,stdout=log,stderr=subprocess.STDOUT,check=True)
    details={}
    if ext=="csv":
        with out.open() as f:
            records=list(csv.DictReader(f))
        assert len(records)==25
        details=dict(frames=len(records),emitted=sum(r["azimuth_deg"]!="" for r in records))
    elif ext=="rttm":
        rows=[s.split() for s in out.read_text().splitlines()]
        assert all(r[0]=="SPEAKER" and r[1]==path.stem and float(r[3])>=0 and float(r[4])>0 for r in rows)
        details=dict(turns=len(rows),speakers=len({r[7] for r in rows}))
    elif ext=="json":
        record=json.loads(out.read_text())
        assert record["conditioning"]=="estimated"
        details=dict(speakers=len(record["speakers"]))
    else:
        info=json.loads(subprocess.check_output(["ffprobe","-v","error","-show_entries",
            "stream=duration_ts,sample_rate,channels","-of","json",out]))["streams"][0]
        assert int(info["sample_rate"])==8000 and info["channels"]==n
        details=dict(waveform=info)
    receipt.write_text(json.dumps(dict(command=cmd,wall_seconds=time.monotonic()-start,
        peak_rss_kib=int((folder/(model+".rss")).read_text()),output_sha256=digest(out),**details),indent=1)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",nargs="*")
    args=parser.parse_args()
    if not args.model:prepare()
    for model in args.model:execute(model)
