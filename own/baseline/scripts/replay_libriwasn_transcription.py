"""Run the switching GSS and ESPnet stages for the four fixed LibriWASN test conditions."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time

from common.file_hash import sha256_file

PAPER = {("200","distributed"): 3.36, ("800","distributed"): 3.60,
         ("200","compact"): 5.13, ("800","compact"): 5.50}
MANIFEST = Path("results/manifests/sessions.jsonl")


def pool(waves, diar, predictions, ids):
    from scripts.reproduce_libricss_gss import independent_counts
    refs = {row["session"]:Path(row["recordings"][0]["audio_paths"][0]).parents[1] / "transcription/meeting_info.txt"
            for row in map(json.loads, MANIFEST.open()) if row["dataset"] == "libricss"}
    if set(refs) != set(ids):
        raise ValueError("Reference transcription roster differs from the original recordings")
    for (room, setup), paper in PAPER.items():
        rows = {}
        for sid in ids:
            base = Path(room) / setup / sid
            path = predictions / base / "asr.json"
            rec = json.loads(path.read_text())
            gss = waves / base / "receipt.json"
            provenance = json.loads(gss.read_text())
            if (rec["dataset"], rec["setup"], rec["session"]) != ("libriwasn"+room, setup, sid):
                raise ValueError(f"Wrong source loaded for {base}")
            if (rec["gss_receipt_sha256"] != sha256_file(gss) or rec["reference_sha256"] != sha256_file(refs[sid])
                    or provenance["diarization_receipt_sha256"] != sha256_file(diar / base / "complete.json")):
                raise ValueError(f"Changed source, activity or recognition input for {base}")
            words, errors, _ = independent_counts(refs[sid], rec["segments"])
            if (words, errors) != (rec["words"], rec["errors"]):
                raise ValueError(f"Independent cpWER mismatch for {base}")
            rows[sid] = dict(words=words, errors=errors, asr_sha256=sha256_file(path))
        errors = sum(row["errors"] for row in rows.values())
        words = sum(row["words"] for row in rows.values())
        (predictions/room/setup/"score.json").write_text(json.dumps(dict(
            dataset="libriwasn"+room, setup=setup, meetings=rows, errors=errors, words=words,
            cpWER_percent=100*errors/words, published_percent=paper, difference_pp=100*errors/words-paper,
            initialization="time", beamformer="switching"), indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["gss", "asr", "score"])
    for name in ("audio", "diarization", "waves", "predictions"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    ids = json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"]
    if len(set(ids)) != 60 or len(ids) != 60:
        raise ValueError("Expected 60 unique original recordings per condition")
    if a.stage == "score":
        pool(a.waves, a.diarization, a.predictions, ids)
        return
    pending = {Path(room)/setup/sid for room,setup in PAPER for sid in ids}
    producing = a.stage == "gss"
    while pending:
        for base in sorted(pending):
            room, _, sid = base.parts
            wave = a.waves / base
            dest = a.predictions / base
            src = a.audio / room / sid
            diar = a.diarization / base
            required = diar/"complete.json" if producing else wave/"receipt.json"
            receipt = wave/"receipt.json" if producing else dest/"asr.json"
            if receipt.exists():
                pending.remove(base)
                continue
            if not required.exists():
                continue
            dest.mkdir(parents=True, exist_ok=True)
            wave.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.TemporaryDirectory(dir=wave.parent if producing else dest) as temp:
                tmp = Path(temp) / ("separation" if producing else "asr.json")
                if producing:
                    args = ["env","SLURM_STEP_NUM_TASKS=1","PYTHONPATH=.runtime/spatiospectral",
                            ".venv/bin/python","-m","evaluation.rebuild.libriwasn_gss",str(src),str(diar),str(tmp)]
                else:
                    bootstrap = 'import runpy,sys;sys.path.append(".venv/lib/python3.11/site-packages");runpy.run_module("evaluation.rebuild.libricss_gss_asr",run_name="__main__")'
                    args = ["--gpu","env","SLURM_STEP_NUM_TASKS=1","TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1",
                            "PYTHONPATH=.runtime/repro16_espnet_deps:.runtime/spatiospectral",
                            ".venv-gpu/bin/python","-c",bootstrap,".runtime/repro16_espnet/from_officials.zip",
                            str(wave),str(MANIFEST),".runtime/repro16_espnet/cache",str(tmp),"--gpu","--libriwasn-recording",str(src)]
                with (dest/(a.stage+".log")).open("a") as log:
                    status = subprocess.run(["bash","scripts/run_rebuild_guarded.sh",*args],stdout=log,stderr=subprocess.STDOUT)
                if status.returncode == 75:
                    time.sleep(15)
                    continue
                status.check_returncode()
                tmp.rename(wave if producing else receipt)
            pending.remove(base)
            print(a.stage, base, flush=True)
        if pending:
            time.sleep(15)
    if not producing:
        pool(a.waves, a.diarization, a.predictions, ids)


if __name__ == "__main__":
    main()
