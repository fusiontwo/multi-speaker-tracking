"""Run the authors' compact/distributed LibriWASN system with blind inference and separate scoring."""
import argparse
import csv
import json
import os
from pathlib import Path
import runpy
import sys
import time
from unittest.mock import patch

from baselines.spatiospectral_diarization.paper_libricss import local_paths
from common.file_hash import sha256_file


def setup_devices(setup):
    return {"compact": ["asnupb7"], "distributed": ["Pixel6a", "Pixel6b", "Pixel7", "Xiaomi"]}[setup]


def organizer_intervals(source):
    with source.open() as inp:
        for spk, begin, end in csv.reader(inp):
            s, e = int(begin), int(end)
            if s < 0 or s >= e:
                raise ValueError("Invalid organizer sample interval")
            yield spk, s, e


def organizer_reference(source, sid):
    return "".join(f"SPEAKER {sid} 1 {s/16000:.7f} {(e-s)/16000:.7f} <NA> <NA> {spk} <NA> <NA>\n"
                   for spk, s, e in organizer_intervals(source)).encode()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--setup",choices=["compact","distributed"], required=True)
    args = p.parse_args()
    room, sid = args.recording.parent.name, args.recording.name
    roster = json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"]
    if room not in ("200","800") or sid not in roster:
        raise ValueError("Not a registered LibriWASN recording")
    tag = "libriwasn"+room
    devices = setup_devices(args.setup)
    observations, inputs = {}, {}
    for d in devices:
        path = (args.recording/(d+".flac")).resolve()
        r = json.loads((args.recording/(d+".json")).read_text())
        if sha256_file(path)!=r["local_sha256"] or r["channels"]!=(4 if d=="asnupb7" else 1):
            raise ValueError(f"Invalid {d} audio")
        observations[d]=str(path)
        inputs[d]=r["original_sha256"]
    local_paths()
    import paderbox as pb
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    receipt = out/"complete.json"
    if receipt.exists():
        existing=json.loads(receipt.read_text())
        if existing["inputs"] != inputs or any(sha256_file(out/f)!=h for f,h in existing["outputs"].items()):
            raise ValueError("Saved output differs")
        return
    db = out/"database.json"
    db.write_text(json.dumps({"datasets":{tag:{sid:{"audio_path":{"observation":observations}}}}}))
    os.environ.setdefault("SLURM_STEP_NUM_TASKS","1")
    sys.argv = ["interspeech_25_final.py","with","libri",f'dsets=["{tag}"]',f'setup={args.setup}',
                f"json_path={db}", f"experiment_dir={out}"]
    # The released script opens a hardcoded lab reference for padding an auxiliary RTTM.
    # No reference or speaker count is required by the three estimators.
    reader = pb.array.interval.from_rttm
    def blind(path,*args,**kwargs):
        if Path(path).name==f"ref_diarization_libriwasn_{room}.rttm":
            return {sid:{}}
        return reader(path,*args,**kwargs)
    start = time.perf_counter()
    with patch.object(pb.array.interval,"from_rttm",blind):
        try:
            runpy.run_module("spatiospectral_diarization.interspeech_25_final",run_name="__main__")
        except SystemExit as exc:
            if exc.code not in (None,0):
                raise
    predicted = sorted(out.glob("diarization_estimates*.rttm"))
    if len(predicted)!=3 or not all(f.stat().st_size for f in predicted):
        raise ValueError("Incomplete original-system hypotheses")
    # Read the recording organizer's annotation only after all inference outputs exist.
    source = args.recording/"vad.csv"
    v = json.loads((args.recording/"vad.json").read_text())
    if sha256_file(source)!=v["original_sha256"]:
        raise ValueError("Changed official VAD")
    ref = out/"reference.rttm"
    ref.write_bytes(organizer_reference(source, sid))
    files = [*predicted, ref]
    tmp = out/"complete.partial"
    tmp.write_text(json.dumps(dict(dataset=tag, meeting=sid, setup=args.setup, devices=devices, inputs=inputs,
        annotation_sha256=v["original_sha256"], blind=True, seconds=time.perf_counter()-start,
        outputs={f.name:sha256_file(f) for f in files}),indent=2)+"\n")
    tmp.replace(receipt)


if __name__=="__main__":
    main()
