"""Recover AMI's original forced word alignments and prepare RPNSD's native 10-second training inputs."""
import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import json
from pathlib import Path
import shlex
import subprocess
import sys
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import soundfile as sf
from common.file_hash import sha256_file


def prepare(archive, manifest, audio, work, evidence):
    split = json.loads(manifest.read_text())["splits"]
    meetings = set(split["train"]["annotated"])
    if len(meetings)!=137 or meetings & (set(split["dev"]["annotated"])|set(split["eval"]["annotated"])):
        raise ValueError("Expected disjoint official train/dev/test meeting identities")
    counts = Counter()
    turns = defaultdict(list)
    words_per_meeting = Counter()
    with ZipFile(archive) as z:
        name = next(p for p in z.namelist() if p.endswith("corpusResources/meetings.xml"))
        ids = {m.get("observation"):{s.get("nxt_agent"):s.get("global_name") for s in m.findall("speaker")}
               for m in ET.fromstring(z.read(name)).findall("meeting")}
        for path in sorted(z.namelist()):
            if not path.startswith("words/") or not path.endswith(".words.xml"):
                continue
            sid, agent, *_ = Path(path).name.split(".")
            if sid not in meetings:
                continue
            for word in ET.fromstring(z.read(path)):
                if word.tag != "w" or word.get("punc") == "true":
                    counts["punctuation" if word.get("punc") == "true" else word.tag] += 1
                    continue
                if not word.get("starttime") or not word.get("endtime"):
                    counts["untimed_words"] += 1
                    continue
                lo,hi=Decimal(word.get("starttime")),Decimal(word.get("endtime"))
                if lo < 0 or hi <= lo:
                    counts["nonpositive_words"] += 1
                    continue
                who=ids[sid][agent]
                if not who:
                    raise ValueError(f"No speaker ID in {path}")
                turns[sid,who].append((lo,hi))
                words_per_meeting[sid]+=1
    if words_per_meeting.keys()!=meetings:
        raise ValueError("Missing training words")
    work.mkdir(parents=True,exist_ok=True)
    evidence.mkdir(parents=True,exist_ok=True)
    src=work/"source"
    src.mkdir(exist_ok=True)
    people=sorted({who for _,who in turns})
    (src/"spk2idx").write_text("".join(f"{who} {i}\n" for i,who in enumerate(people)))
    stats={}
    with (src/"rttm").open("w") as lab, (src/"wav.scp").open("w") as waves, (src/"utt2dur").open("w") as dur:
        for sid in sorted(meetings):
            path=(audio/(sid+".flac")).resolve(strict=True)
            verified=json.loads((audio/(sid+".json")).read_text())
            if sha256_file(path)!=verified["flac_sha256"]:
                raise ValueError(f"Source waveform changed: {sid}")
            info=sf.info(path)
            if info.samplerate!=16000:
                raise ValueError(f"Wrong AMI sample rate: {sid}")
            print(sid, "ffmpeg -nostdin -v error -i", shlex.quote(str(path)),
                  "-af 'pan=mono|c0=c0' -c:a pcm_s16le -f wav - |",file=waves)
            print(sid, f"{info.frames/16000:.7f}",file=dur)
            lines=[]
            for meeting, who in sorted(k for k in turns if k[0]==sid):
                # The native target loader merges exactly adjacent regions of one speaker.
                merged=[]
                for lo,hi in sorted(turns[meeting,who]):
                    if merged and lo<=merged[-1][1]:
                        merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
                    else:
                        merged.append((lo,hi))
                for lo,hi in merged:
                    lines.append((lo,hi,who))
            for lo,hi,who in sorted(lines):
                print(f"SPEAKER {sid} 1 {lo} {hi-lo} <NA> <NA> {who} <NA> <NA>",file=lab)
            stats[sid]=dict(words=words_per_meeting[sid],turns=len(lines),frames=info.frames,
                            wav_sha256=verified["wav_sha256"])
    result=dict(training_meetings=len(stats), speakers=len(people), words=sum(words_per_meeting.values()),
                turns=sum(v["turns"] for v in stats.values()), per_meeting=stats, excluded_events=counts,
                zip_sha256=sha256_file(archive), split_sha256=sha256_file(manifest),
                inputs={p.name:sha256_file(p) for p in (src/"rttm",src/"spk2idx",src/"utt2dur",src/"wav.scp")},
                source="https://groups.inf.ed.ac.uk/ami/corpus/transcription.shtml",
                scope="Official AMI forced-aligned lexical word timings, train meetings only. The paper's exact treatment of vocal sounds and pauses is unspecified.")
    (evidence/"forced_words.json").write_text(json.dumps(result,indent=2)+"\n")
    return src


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("repo","archive","split","audio","work","evidence"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    src=prepare(a.archive,a.split,a.audio,a.work,a.evidence)
    dest=(a.work/"chunks").resolve()
    for d in ("tmp","wav","label"):
        (dest/d).mkdir(parents=True,exist_ok=True)
    subprocess.run([sys.executable,"-u",str(a.repo/"scripts/split_utt.py"),str(src),str(dest),"--uttlen","10","--sample_rate","8000"],check=True)
    for script in ("prepare_wav_scp","prepare_label_scp"):
        subprocess.run([sys.executable,str(a.repo/f"scripts/{script}.py"),str(dest)],check=True)
