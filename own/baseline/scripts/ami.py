"""Infer from original audio for one AMI condition, retain outputs and score the full test split."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import torch
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

def digest(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""): h.update(block)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=["community","diarizen"])
    p.add_argument("mic",choices=["Array1-01","Mix-Headset"])
    p.add_argument("--store",type=Path,required=True)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    root=a.store.resolve()
    setup=root/"upstream/ami-setup"
    assets=root/"assets"
    if a.model=="diarizen" and a.mic!="Array1-01": p.error("DiariZen publishes AMI-SDM.")
    recordings=(setup/"lists/test.meetings.txt").read_text().split()
    files={}
    if a.smoke:
        files["EN2002a_30s"]=root/"upstream/diarizen/example/EN2002a_30s.wav"
    else:
        rows=json.loads((root/"evidence/ami-mirror.json").read_text())
        for row in rows:
            if row["mic"]==a.mic:
                wav=root/row["file"]
                if digest(wav)!=row["sha256"]: raise ValueError(wav)
                files[row["session"]]=wav
        if len(recordings)!=16 or set(recordings)!=set(files): raise ValueError("AMI test roster differs")
    if a.model=="community":
        from pyannote.audio import Pipeline
        model=Pipeline.from_pretrained(assets/"community")
        model.to(torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    else:
        from diarizen.pipelines.inference import DiariZenPipeline
        model=DiariZenPipeline(assets/"diarizen",str(assets/"wespeaker/pytorch_model.bin"))
    a.output.mkdir(parents=True,exist_ok=False)
    metric=DiarizationErrorRate(collar=0,skip_overlap=False)
    rows=[]
    for session,wav in files.items():
        print(session,wav,flush=True)
        if a.model=="community":
            hyp=model(str(wav)).speaker_diarization
        else:
            hyp=model(str(wav),sess_name=session)
        hyp.uri=session
        dest=a.output/(session+".rttm")
        with dest.open("w") as out: hyp.write_rttm(out)
        row={"session":session,"audio_sha256":digest(wav),"rttm_sha256":digest(dest)}
        if not a.smoke:
            ref=setup/"only_words/rttms/test"/(session+".rttm")
            uem=setup/"uems/test"/(session+".uem")
            detail=metric(load_rttm(ref)[session],hyp,uem=load_uem(uem)[session],detailed=True)
            row.update(ref_sha256=digest(ref),uem_sha256=digest(uem),components=detail)
        rows.append(row)
        (a.output/"sessions.json").write_text(json.dumps(rows,indent=2)+"\n")
    if a.smoke:return
    report={"model":a.model,"mic":a.mic,"recordings":len(rows),"pyannote_DER_percent":100*abs(metric)}
    if a.model=="diarizen":
        # Match the author's released scoring command, including handling of scoring regions.
        scorer=root/"upstream/diarizen/dscore/score.py"
        cmd=[sys.executable,str(scorer),"-r",*[str(setup/"only_words/rttms/test"/(s+".rttm")) for s in recordings],"-s",*[str(a.output/(s+".rttm")) for s in recordings],"--collar","0"]
        res=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        (a.output/"dscore.log").write_text(res.stdout)
        res.check_returncode()
    (a.output/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)

if __name__=="__main__":
    main()
