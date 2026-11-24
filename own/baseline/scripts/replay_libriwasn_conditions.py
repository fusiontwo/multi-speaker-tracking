"""Run each available verified LibriWASN recording through the four published diarization conditions."""
import argparse
import json
from pathlib import Path
import subprocess
import time


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio",type=Path)
    p.add_argument("out",type=Path)
    args=p.parse_args()
    ids=json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"]
    waiting={(room,setup,sid) for room in ("200","800") for setup in ("compact","distributed") for sid in ids}
    while waiting:
        made_progress=False
        for room,setup,sid in sorted(waiting):
            src=args.audio/room/sid
            dest=args.out/room/setup/sid
            needed=["vad","asnupb7"] if setup=="compact" else ["vad","Pixel6a","Pixel6b","Pixel7","Xiaomi"]
            if not all((src/(name+".json")).is_file() for name in needed):
                continue
            dest.mkdir(exist_ok=True,parents=True)
            with (dest/"run.log").open("a") as log:
                status=subprocess.run(["bash","scripts/run_rebuild_guarded.sh","env","PYTHONPATH=.runtime/spatiospectral",
                    ".venv/bin/python","-u","-m","baselines.spatiospectral_diarization.paper_libriwasn",str(src),str(dest),
                    "--setup",setup],stdout=log,stderr=subprocess.STDOUT).returncode
            if status==75:
                time.sleep(15)
                continue
            if status or not (dest/"complete.json").is_file():
                raise RuntimeError(f"Failed {room}/{setup}/{sid}, see {dest}/run.log")
            waiting.remove((room,setup,sid))
            print(room,setup,sid,flush=True)
            made_progress=True
        if not made_progress:
            time.sleep(20)
    # Score exactly 60 recordings in each cell with the same zero-collar overlapping reference.
    for room in ("200","800"):
        for setup in ("compact","distributed"):
            base=args.out/room/setup
            subprocess.run([".venv/bin/python","-m","scripts.score_libriwasn_diarization",
                            str(args.audio),str(base),str(base/"refined_scores"),"--complete"],check=True)
            for stage in ("mm","wo_mm","spattial"):
                joined=base/f"{stage}.rttm"
                ref=base/"references.rttm"
                files=[base/sid/f"diarization_estimates_{stage}_libriwasn{room}.rttm" for sid in sorted(ids)]
                joined.write_bytes(b"".join(path.read_bytes() for path in files))
                ref.write_bytes(b"".join((base/sid/"reference.rttm").read_bytes() for sid in sorted(ids)))
                with (base/f"{stage}_dscore.log").open("w") as log:
                    subprocess.run([".venv/bin/python","vendor/dscore/score.py","-r",str(ref),"-s",str(joined),
                                    "--collar","0","--n_digits","6"],check=True,stdout=log,stderr=subprocess.STDOUT)


if __name__=="__main__":
    main()
