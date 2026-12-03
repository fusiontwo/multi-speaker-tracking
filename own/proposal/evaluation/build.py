"""Make the oracle manifests, modality projections and blind review packets."""
import csv
import hashlib
import io
import json
from pathlib import Path

import soundfile as sf
from cohort import DEVICE, ROOT, VERSIONS, partition

M = ROOT / "manifests"
KEY = ["meeting_id","utterance_id","start_time","end_time","duration"]

def write_csv(path, rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    content = stream.getvalue().encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing manifest differs: {path}")
        return
    path.write_bytes(content)

def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",",":"))

def locate(rel):
    for top in ("local","supplement"):
        p = ROOT/"data"/top/rel
        if p.is_file(): return p
    raise FileNotFoundError(rel)

def main():
    inventory = [Path(json.loads(line)["path"]).relative_to("benchmark-datasets")
                 for line in (ROOT/"data/inventory.jsonl").read_text().splitlines()]
    meetings = sorted({p.parent.parent for p in inventory if p.parts[-2:] == (DEVICE,"ch0.wav")})
    all_rows = {"enrollment":[], "evaluation":[]}
    views = {k:{m:[] for m in "LSV"} for k in all_rows}
    audit, reviewers = [], []
    for rel in meetings:
        split, version, _, mid = rel.parts
        assert VERSIONS[split] == version
        gt = locate(rel/"gt_transcription.json")
        rows, enroll, evaluation = partition(gt)
        audit.append(dict(meeting_id=mid, split=split, enrollment=len(enroll), evaluation=len(evaluation)))
        if not evaluation: continue
        dev = next(d for d in json.loads(locate(rel/"devices.json").read_text())
                   if d["device_name"] == "plaza_0" and d["is_mc"])
        channels = dev["wav_file_names"].split(",")
        assert channels == [f"{DEVICE}/ch{i}.wav" for i in range(7)] and dev["channels_num"] == 7
        files = [locate(rel/p) for p in channels]
        info = [sf.info(p) for p in files]
        assert len({i.frames for i in info}) == 1 and all(i.channels==1 and i.samplerate==16000 for i in info)
        meta = json.loads(locate(rel/"gt_meeting_metadata.json").read_text())
        roster = sorted({r["speaker_id"] for r in enroll},
                        key=lambda s:hashlib.sha256(f"20261203/{mid}/{s}".encode()).digest())
        assert set(roster) == set(meta["ParticipantAliases"])
        labels = {s:chr(65+i) for i,s in enumerate(roster)}
        enrollment_text = [(labels[r["speaker_id"]],r["text"]) for r in enroll]
        relative = [str(p.relative_to(ROOT/"data")) for p in files]
        for phase, subset in [("enrollment",enroll),("evaluation",evaluation)]:
            for r in subset:
                a,b = r["start_time"],r["end_time"]
                assert 0 <= a < b <= info[0].duration
                key = dict(zip(KEY,[mid,r["utterance_id"],a,b,round(b-a,6)]))
                label = labels[r["speaker_id"]]
                common = key | ({"speaker":label} if phase=="enrollment" else {})
                history = [q["text"] for q in rows if q["end_time"] <= a][-10:]
                linguistic = {"text":r["text"]}
                if phase=="evaluation": linguistic["history"]=compact(history)
                views[phase]["L"].append(common | linguistic)
                views[phase]["S"].append(common | {"channels":compact(relative)})
                views[phase]["V"].append(common | {"channel":relative[0]})
                all_rows[phase].append(key | dict(speaker=label,source_speaker=r["speaker_id"],
                    text=r["text"],split=split,device=DEVICE,room=meta["Room"],
                    condition=meta["Hashtags"],num_speakers=len(roster)))
                if phase=="evaluation":
                    reviewers.append(dict(meeting_id=mid,utterance_id=r["utterance_id"],
                         enrollment=compact(enrollment_text),history=compact(history),text=r["text"],
                         plausible_ids="",reviewer=""))
    for phase, rows in all_rows.items():
        write_csv(M/f"{phase}.csv", rows)
        for m, projected in views[phase].items(): write_csv(M/m/f"{phase}.csv", projected)
    write_csv(M/"cohort_flow.csv",audit)
    write_csv(M/"blind_review.csv",reviewers)
    print({k:len(v) for k,v in all_rows.items()}, "meetings", sum(r["evaluation"]>0 for r in audit))

if __name__=="__main__": main()
