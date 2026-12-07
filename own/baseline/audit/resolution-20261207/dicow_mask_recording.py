"""Run the public single-recording CLI on an independently annotated long-form AMI development excerpt."""
import hashlib
import json
import re
from pathlib import Path
import subprocess
import tempfile

here=Path(__file__).resolve().parent
root=here.parents[1]
def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src,"sha256").hexdigest()

def record_output(result):
    output=root/".artifacts/outputs/dicow-mask-recording-20261207/IB4001.json"
    output.parent.mkdir(exist_ok=True,parents=True)
    data=(json.dumps(result,ensure_ascii=False,indent=2)+"\n").encode()
    if output.exists():
        assert output.read_bytes()==data
    else:
        pending=output.with_suffix(".pending")
        pending.write_bytes(data)
        pending.replace(output)
    transcript=result["per_speaker"]["FIE038"]
    return dict(path=str(output.relative_to(root)),sha256=digest(output),speakers=result["speakers"],
                timing_mode=result["longform_frame_count"],timestamp_seconds=[float(t) for t in re.findall(r"<\|(\d+\.\d+)\|>",transcript)])

def main():
    data=root/".artifacts/outputs/lseend-paperfaithful-20261202/A/data-dev"
    uid="IB4001"
    start,end=7.81,39.06
    speakers=dict(line.split() for line in (data/"utt2spk").read_text().splitlines())
    active=[]
    for line in (data/"segments").read_text().splitlines():
        utt,rec,begin,finish=line.split()
        if rec!=uid: continue
        left=max(start,float(begin))
        right=min(end,float(finish))
        if left<right:
            active.append((left-start,right-left,speakers[utt]))
    assert {speaker for _,_,speaker in active}=={"FIE038"}
    with tempfile.TemporaryDirectory() as name:
        work=Path(name)
        wav=work/(uid+".wav")
        subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-ss",str(start),"-i",str(data/(uid+".wav")),
                        "-t",str(end-start),"-ar","16000","-ac","1",str(wav)],check=True)
        rttm=work/"activity.rttm"
        rttm.write_text("".join(f"SPEAKER {uid} 1 {a:.3f} {b:.3f} <NA> <NA> {s} <NA> <NA>\n" for a,b,s in active))
        out=work/"result.json"
        command=["python3","-Bm","research_baseline.inference","dicow",str(wav),str(out),
                 "--activity-rttm",str(rttm),"--conditioning","oracle","--respect-frame-mask"]
        subprocess.run(["/usr/bin/time","-o",str(work/"time"),"-f","%e %M",*command],check=True,cwd=root)
        result=json.loads(out.read_bytes())
        assert result["longform_frame_count"]=="attention_mask" and result["speakers"]==["FIE038"]
        assert result["per_speaker"]["FIE038"] and digest(rttm)==result["activity_sha256"]
        duration,rss=(work/"time").read_text().split()
        receipt=dict(uid=uid,start_seconds=start,end_seconds=end,conditioning="oracle",mask_source=digest(data/"segments"),
                     source_sha256=digest(data/(uid+".wav")),audio_sha256=digest(wav),activity_sha256=digest(rttm),
                     runtime_seconds=float(duration),peak_rss_kib=int(rss),result=record_output(result))
    path=here/"dicow-mask-recording.json"
    pending=path.with_suffix(".pending")
    pending.write_text(json.dumps(receipt,indent=1)+"\n")
    pending.replace(path)

if __name__=="__main__":
    main()
