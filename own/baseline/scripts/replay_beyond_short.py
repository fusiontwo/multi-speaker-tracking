"""Run the fixed NOTSOFAR transfer as bounded CPU batches and verify the complete original roster."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from baselines.beyond_der.train import select_recording
from evaluation.io import digest, read_jsonl, write_jsonl


def run(checkpoint, output, manifest):
    meetings = sorted((s for s in read_jsonl(manifest) if s["dataset"]=="notsofar" and s["split"]=="test"),
                      key=lambda s:s["session"])
    rows = [dict(dataset=s["dataset"],session=s["session"],split="test",recordings=[select_recording(s)]) for s in meetings]
    if len({s["session"] for s in rows}) != len(rows) or len(rows)!=129:
        raise ValueError("Expected 129 different registered NOTSOFAR transfer recordings")
    if any(s["recordings"][0]["duration"]>480 for s in rows):
        raise ValueError("Recording outside the bounded CPU workload")
    output.mkdir(parents=True,exist_ok=True)
    ck = digest(checkpoint)
    spec = dict(checkpoint_sha256=ck,manifest_sha256=digest(manifest),seed=2026,order="reverse meeting order, batches of eight",
                source={str(p):digest(p) for p in [Path(__file__),*sorted(Path("baselines/beyond_der").glob("*.py"))]},
                recordings={r["session"]:[digest(p) for p in r["recordings"][0]["audio_paths"]] for r in rows})
    with (output/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        stamp = output/"protocol.json"
        if stamp.exists() and json.loads(stamp.read_text())!=spec:
            raise ValueError("Different weights, sources, recording roster or waveforms on restart")
        if not stamp.exists():
            stamp.write_text(json.dumps(spec,indent=2)+"\n")
        write_jsonl(output/"inputs.jsonl",rows)
        predictions = []
        reverse = list(reversed(rows))
        for start in range(0,len(reverse),8):
            group=reverse[start:start+8]
            d=output/f"batch_{start:03d}"
            d.mkdir(exist_ok=True)
            result=d/"predictions.jsonl"
            if not (d/"sha256").exists():
                waveforms=d/"inputs.jsonl"
                write_jsonl(waveforms,group)
                tmp=d/"pending.jsonl"
                subprocess.run([sys.executable,"-m","baselines.beyond_der.run","infer","--manifest",str(waveforms),
                                "--checkpoint",str(checkpoint),"--dataset","notsofar","--split","test","--device","cpu",
                                "--output",str(tmp),"--run-id","count-transfer","--seed","2026","--memory-efficient-attention"],check=True)
                tmp.replace(result)
                (d/"sha256").write_text(digest(result)+"\n")
            if digest(result)!=(d/"sha256").read_text().strip():
                raise ValueError("Interrupted or altered native predictions")
            for row,pred in zip(group,read_jsonl(result),strict=True):
                if (pred["session"]!=row["session"] or pred["checkpoint_sha256"]!=ck or
                        pred["recording"]!=row["recordings"][0]["recording"] or pred["seed"]!=2026):
                    raise ValueError("Inconsistent meeting, seed, recording or checkpoint")
                predictions.append(pred)
        write_jsonl(output/"predictions.jsonl",sorted(predictions,key=lambda r:r["session"]))
        score=output/"score.json"
        if score.exists():
            if json.loads(score.read_text())["predictions_sha256"]!=digest(output/"predictions.jsonl"):
                raise ValueError("Old score belongs to different predictions")
        else:
            subprocess.run([sys.executable,"-m","scripts.audit_beyond_count",str(checkpoint),str(output),
                            "--dataset","notsofar","--manifest",str(manifest),"--memory-efficient-attention","--rescore-to",str(score)],check=True)
        subprocess.run([sys.executable,"-m","scripts.verify_beyond_native",str(manifest),str(output),"--dataset","notsofar"],check=True)


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--manifest",type=Path,default=Path("results/manifests/sessions.jsonl"))
    a=p.parse_args()
    run(a.checkpoint,a.output,a.manifest)
