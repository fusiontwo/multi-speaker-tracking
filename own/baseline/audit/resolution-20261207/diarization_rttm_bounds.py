"""Recheck actual AISHELL RTTMs against the ASR recording contract and exercise the recording CLI."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import soundfile

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0,str(root))
from research_baseline.inference.activity import read_turns
from research_baseline.inference.run import clip_rttm

art = root / ".artifacts"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(raw, bounded, audio, uid):
    info = soundfile.info(audio)
    duration = info.frames / info.samplerate
    text = raw.read_bytes()
    try:
        read_turns(text, uid, duration)
    except ValueError as exc:
        failure = str(exc)
    else:
        failure = None
    turns = read_turns(bounded.read_bytes(), uid, duration)
    native = [s.split() for s in text.splitlines() if s.startswith(b"SPEAKER")]
    expected = sorted((float(s[3]), min(duration, float(s[3]) + float(s[4])), s[7].decode())
                      for s in native if float(s[3]) < duration)
    got = sorted((t["start"], t["end"], t["speaker"]) for t in turns)
    assert len(got) == len(expected)
    for x,y in zip(got,expected,strict=True):
        assert x[2] == y[2] and abs(x[0]-y[0])<1e-9 and abs(x[1]-y[1])<1e-9
    return dict(frames=info.frames,rate=info.samplerate,native_error=failure,turns=len(got),
                excess_seconds=max(0,max((float(s[3])+float(s[4]) for s in native),default=0)-duration),
                native_sha256=sha(raw), bounded_sha256=sha(bounded))


def archive(temp):
    rows = {}
    for model in ("diarizen","diarizen-v2"):
        case = art / "outputs" / (model+"-aishell4-sox")
        items = sorted(case.glob("*.rttm"))
        assert len(items)==20
        for item in items:
            audio = item.with_suffix(".flac")
            info = soundfile.info(audio)
            key = model+"-"+item.stem
            bounded = temp / (key+".rttm")
            clip_rttm(item,bounded,info.frames,info.samplerate)
            rows[key]=verify(item,bounded,audio,item.stem)
    return rows



def score(temp):
    reference = art/"src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AISHELL4/rttm"
    scorer = art/"src/diarizen/dscore/score.py"
    evidence = json.loads((here/"diarization-rttm-archive.json").read_bytes())
    result = {}
    def ders(table, keys):
        lines = [line.split() for line in table.splitlines()]
        by_uri = {row[0]:float(row[1]) for row in lines if row and row[0] in keys}
        assert set(by_uri) == keys
        overall, = [float(row[3]) for row in lines if row[:3]==["***","OVERALL","***"]]
        return overall, by_uri
    for model in ("diarizen","diarizen-v2"):
        folder = art/"outputs"/(model+"-aishell4-sox")
        dest = temp/model
        dest.mkdir()
        original = sorted(folder.glob("*.rttm"))
        assert len(original)==20
        inputs = []
        for raw in original:
            info = soundfile.info(raw.with_suffix(".flac"))
            bounded = dest/raw.name
            clip_rttm(raw,bounded,info.frames,info.samplerate)
            known = evidence[model+"-"+raw.stem]
            assert sha(raw)==known["native_sha256"] and sha(bounded)==known["bounded_sha256"]
            inputs.append(bounded)
        native = folder/"dscore-precise.txt"
        if not native.exists():
            native = folder/"dscore.txt"
        cmd = [str(art/"env/diarizen-gpu/bin/python"),str(scorer),"-r",str(reference),"-s",
               *map(str,inputs),"--collar","0","--n_digits","15"]
        scored = subprocess.run(cmd,check=True,capture_output=True,text=True)
        keys = {p.stem for p in original}
        before, old = ders(native.read_text(),keys)
        after, new = ders(scored.stdout,keys)
        result[model] = dict(recordings=len(keys),native_der=before,bounded_der=after,
                             der_change_pp=after-before,changed_meetings={
                                 k:[old[k],new[k]] for k in sorted(keys) if old[k]!=new[k]},
                             original_table_sha256=sha(native),bounded_table_sha256=hashlib.sha256(scored.stdout.encode()).hexdigest(),
                             reference_sha256=sha(reference),score_py_sha256=sha(scorer))
    return result


def cli(temp):
    cases = [("ami",art/"src/diarizen/example/EN2002a_30s.wav","3.06"),
             ("locata",art/"outputs/locata-research-cli-20261207/1-16000/locata-task2-dev1.wav","5.55")]
    rows={}
    for key,source,seconds in cases:
        audio=temp/(key+".wav")
        subprocess.run(["ffmpeg","-nostdin","-loglevel","error","-i",source,"-t",seconds,"-ac","1","-ar","16000","-c:a","pcm_s16le",audio],check=True)
        targets=[]
        for mode in ("native","bounded"):
            destination=temp/f"{key}-{mode}.rttm"
            cmd=["/usr/bin/python3","-B","-m","research_baseline.inference","diarizen-v2",str(audio),str(destination)]
            if mode=="bounded":
                cmd.append("--clip-to-audio")
            subprocess.run(cmd,cwd=root,check=True)
            targets.append(destination)
        rows[key]=dict(verify(*targets,audio,key),audio_sha256=sha(audio),source=str(source))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind",choices=("archive","cli","score"))
    kind=parser.parse_args().kind
    with TemporaryDirectory() as directory:
        result={"archive":archive,"cli":cli,"score":score}[kind](Path(directory))
    path=here/f"diarization-rttm-{kind}.json"
    pending=path.with_suffix(".pending")
    pending.write_text(json.dumps(result,indent=1)+"\n")
    pending.replace(path)
