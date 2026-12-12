import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from build import ROOT, M, KEY, locate
from cohort import VERSIONS, DEVICE

def read(path):
    with path.open(newline="") as stream: return list(csv.DictReader(stream))

def validate():
    rows={p:read(M/f"{p}.csv") for p in ("enrollment","evaluation")}
    for phase,data in rows.items():
        for m in "LSV":
            view=read(M/m/f"{phase}.csv")
            assert len(view)==len(data)
            expected={"L":{"text"}, "S":{"channels"}, "V":{"channel"}}[m]|set(KEY)
            if phase=="enrollment": expected.add("speaker")
            elif m=="L": expected.add("history")
            assert set(view[0])==expected
            for v,r in zip(view,data):
                assert all(v[k]==r[k] for k in set(v)&set(r))
                if m=="L": continue
                paths=[v["channel"]] if m=="V" else json.loads(v["channels"])
                assert [Path(p).name for p in paths]==[f"ch{i}.wav" for i in range(len(paths))]
                assert len(paths)==(7 if m=="S" else 1)
                assert all(Path(p).parts[-3:-1]==(r["meeting_id"],DEVICE) for p in paths)
    keys=lambda rs:{(r["meeting_id"],r["utterance_id"]) for r in rs}
    enroll,evalu=rows.values()
    assert keys(enroll).isdisjoint(keys(evalu)) and len(keys(evalu))==len(evalu)
    hist={(r["meeting_id"],r["utterance_id"]):json.loads(r["history"]) for r in read(M/"L/evaluation.csv")}
    for mid in sorted({r["meeting_id"] for r in evalu}):
        e=[r for r in enroll if r["meeting_id"]==mid]
        v=[r for r in evalu if r["meeting_id"]==mid]
        assert set(Counter(r["speaker"] for r in e).values())=={3}
        assert min(float(r["start_time"]) for r in v)>=max(float(r["end_time"]) for r in e)
        mapped={r["source_speaker"]:r["speaker"] for r in e}
        assert len(set(mapped.values()))==len(mapped)
        split=e[0]["split"]
        source=json.loads(locate(Path(split)/VERSIONS[split]/"MTG"/mid/"gt_transcription.json").read_text())
        speech=[(i,q) for i,q in enumerate(source) if q["text"].strip() not in ("","<BA/>") and q["end_time"]>q["start_time"]]
        speech.sort(key=lambda x:(x[1]["start_time"],x[1]["end_time"],x[0]))
        for r in e+v:
            idx=int(r["utterance_id"][1:]); q=source[idx]
            assert (q["speaker_id"],q["text"],q["start_time"],q["end_time"])==(r["source_speaker"],r["text"],float(r["start_time"]),float(r["end_time"]))
            assert mapped[q["speaker_id"]]==r["speaker"]
            assert all(i==idx or other["end_time"]<=q["start_time"] or other["start_time"]>=q["end_time"] for i,other in speech)
            if (mid,r["utterance_id"]) in hist:
                assert hist[mid,r["utterance_id"]]==[other["text"] for _,other in speech if other["end_time"]<=q["start_time"]][-10:]
    for line in (M/"frozen.sha256").read_text().splitlines():
        sha,path=line.split("  ",1)
        assert hashlib.sha256((M/path).read_bytes()).hexdigest()==sha
    print(f"Verified {len(enroll)} enrollment and {len(evalu)} evaluation rows, original intervals, fixed labels, prior text, projected inputs and frozen file digests.")
if __name__=="__main__":validate()
