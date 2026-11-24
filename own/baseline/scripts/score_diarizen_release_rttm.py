"""Score complete DiariZen outputs with the author's millisecond RTTM serialization and dscore invocation."""
import argparse
import json
from pathlib import Path
import subprocess

from pyannote.core import Annotation, Segment
from evaluation.io import digest

DSCORE = Path("vendor/dscore")
REV = "e02f949ac6592279300a2c33d03daf9e0c12fd27"


def compare(roster, predictions, ref, uem, out):
    ids = json.loads(roster.read_text())["sessions"]
    if not ids or set(ids) != {p.stem for p in predictions.glob("*.json")} or len(ids)!=len(set(ids)):
        raise ValueError("Scoring requires exactly the full registered inference roster")
    rev = subprocess.check_output(["git","-C",str(DSCORE),"rev-parse","HEAD"],text=True).strip()
    if rev!=REV or subprocess.run(["git","-C",str(DSCORE),"diff","--quiet","HEAD","--","score.py","scorelib"]).returncode:
        raise ValueError("Different source from the author's dscore submodule")
    out.mkdir(exist_ok=True,parents=True)
    native=out/"release_rttm"
    native.mkdir(exist_ok=True)
    recording={}
    for sid in sorted(ids):
        fn=predictions/(sid+".json")
        raw=predictions/(sid+".rttm")
        row=json.loads(fn.read_text())
        ann=Annotation(uri=sid)
        for i,segment in enumerate(row["segments"]):
            ann[Segment(segment["start"],segment["end"]),i]=segment["speaker"]
        (native/(sid+".rttm")).write_text(ann.to_rttm())
        recording[sid]=dict(predictions_sha256=digest(fn),high_precision_rttm_sha256=digest(raw),
                            release_rttm_sha256=digest(native/(sid+".rttm")),audio_sha256=row["audio_sha256"])
    reports={}
    for precision,folder in (("release",native),("nine_decimals",predictions)):
        for explicit in (False,True):
            name=precision+("_explicit_uem" if explicit else "_implicit_uem")
            command=[str(Path(".venv/bin/python").absolute()),str(DSCORE/"score.py"),"-r",str(ref),"-s",*[str(folder/(sid+".rttm")) for sid in sorted(ids)],
                     "--collar","0","--n_digits","6",*(["-u",str(uem)] if explicit else [])]
            run=subprocess.run(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            log=out/(name+".log")
            log.write_text(run.stdout)
            run.check_returncode()
            overall,=[r for r in run.stdout.splitlines() if "*** OVERALL ***" in r]
            der,jer,*_=overall.split("*** OVERALL ***")[1].split()
            reports[name]=dict(DER_percent=float(der),JER_percent=float(jer),log_sha256=digest(log))
    result=dict(recordings=len(ids),dscore_revision=rev,reference_sha256=digest(ref),uem_sha256=digest(uem),
                roster_sha256=digest(roster),hypotheses=recording, scores=reports,
                release_recipe="pyannote Annotation.to_rttm and dscore without an explicit UEM, zero collar, overlap scored",
                publication_scope="The public three-corpus pruning recipe supplies this scorer invocation. "
                "A distinct eight-corpus scoring command was not supplied with the v2 weights.")
    (out/"score.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(reports))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("roster","predictions","ref","uem","out"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    compare(a.roster,a.predictions,a.ref,a.uem,a.out)
