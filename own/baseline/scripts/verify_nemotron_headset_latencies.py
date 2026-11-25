"""Recompute full headset DER and speaker counts from the emitted RTTMs at all three paper latencies."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import re
import subprocess
import numpy as np
import soundfile as sf

from evaluation.io import digest, read_jsonl, read_rttm_recording
from evaluation.metrics import diarization

# Latency order here follows Table 1, not the scores in the local runs.
LATENCIES = ("30.4", "1.04", "0.32")
EXPECTED = {g+l for g in ("EN2002", "ES2004", "IS1009", "TS3003") for l in "abcd"}


def ali_card(path):
    content = path.read_bytes()
    oid = hashlib.sha1(f"blob {len(content)}\0".encode()+content).hexdigest()
    if oid != "c37ab4283303b52429df1e73b4d3ba809dff7d96":
        raise ValueError("Different NVIDIA model-card revision")
    section = content.decode().split("#### AliMeeting Test Near\n",1)[1].split("\n#### ",1)[0]
    cells = {}
    for line in section.splitlines():
        fields = [cell.strip().replace("**","") for cell in line.strip().strip("|").split("|")]
        if fields[0] == "`Nemotron-3-Diarization`":
            cells[fields[1].removesuffix(" s")] = dict(zip(("DER_percent","SCA_percent","count_MAE"),
                                                              map(float,fields[2:]),strict=True))
    if set(cells) != {*LATENCIES, "0.64"}:
        raise ValueError("Missing AliMeeting Near release results")
    weight = digest(Path("checkpoints/nemotron3_diarization/Nemotron-3-Diarization.nemo"))
    if weight != "867c53f552998f772e5b5e5c082962ae85ee7ca5669c2bc17d7f615133d4e96d":
        raise ValueError("Native checkpoint differs from the pinned NVIDIA LFS object")
    return dict(revision="f9b0717c21ca5e0e18dfe3c573da4a37f3e8f1fa", git_blob=oid,sha256=digest(path),
                native_checkpoint_sha256=weight, latency=cells)


def verify_ali_mixes(inputs, release):
    original = json.loads(release.read_text())
    groups = defaultdict(list)
    for name, source in original["audio"].items():
        if "/Test_Ali_near/" in name:
            groups[Path(name).stem.split("_N_")[0]].append(source)
    if set(groups) != set(original["references"]) or len(groups) != 20 or sum(map(len,groups.values())) != 60:
        raise ValueError("Expected 60 original near-field microphones from 20 meetings")
    verified = {}
    for sid, sources in groups.items():
        ref = original["references"][sid]
        if digest(ref["path"]) != ref["sha256"] or not 2 <= len(sources) <= 4:
            raise ValueError(f"Invalid forced-alignment reference or near-field group: {sid}")
        with ExitStack() as stack:
            recordings = []
            for source in sources:
                if digest(source["path"]) != source["flac_sha256"]:
                    raise ValueError(f"Changed released near-field microphone: {source['path']}")
                mic = stack.enter_context(sf.SoundFile(source["path"]))
                if (mic.channels, mic.samplerate, mic.frames) != (1,16000,source["frames"]):
                    raise ValueError(f"Unexpected source clock: {source['path']}")
                recordings.append(mic)
            mix = stack.enter_context(sf.SoundFile(inputs/(sid+".flac")))
            if (mix.channels, mix.samplerate, mix.frames) != (1,16000,max(s.frames for s in recordings)):
                raise ValueError(f"Unexpected headset mix clock: {sid}")
            for block in mix.blocks(blocksize=65536, dtype="int16"):
                total = np.zeros(len(block), dtype=np.int32)
                for mic in recordings:
                    segment = mic.read(len(block), dtype="int16")
                    total[:len(segment)] += segment
                quotient, remainder = np.divmod(total, len(recordings))
                tie = 2*remainder == len(recordings)
                nearest = quotient + ((2*remainder > len(recordings)) | (tie & (quotient%2 == 1)))
                if not np.array_equal(nearest, block):
                    raise ValueError(f"Headset mean differs from original microphones: {sid}")
            verified[sid] = dict(frames=mix.frames, components={s["path"]:s["flac_sha256"] for s in sources},
                                 reference_sha256=ref["sha256"])
    return verified


def evaluate(inputs, folder, paper, ali_release=None):
    dataset = "ali-near" if ali_release else "ami-mhm"
    mixes = verify_ali_mixes(inputs, ali_release) if ali_release else {}
    expected = set(mixes) if ali_release else EXPECTED
    text = subprocess.check_output(["pdftotext", "-layout", str(paper), "-"], text=True)
    targets = {}
    for line in text.splitlines():
        match = re.match(r"\s*Nemotron 3 Diarization\s+(30\.4|1\.04|0\.32) s\s+((?:\d+\.\d+\s+){7}\d+\.\d+)\s*$", line)
        if match:
            values = match[2].split()
            targets[match[1]] = float(values[2 if ali_release else 4])
    if set(targets) != set(LATENCIES):
        raise ValueError("Expected three published headset DER cells")
    roster = json.loads((inputs/"input_receipt.json").read_text())
    if (roster["microphone"] != dataset or set(roster["recordings"]) != expected
            or digest(inputs/"manifest.jsonl") != roster["manifest_sha256"]):
        raise ValueError("Changed headset roster or manifest")
    items = read_jsonl(inputs/"manifest.jsonl")
    if len(items) != len(expected):
        raise ValueError("Incomplete headset input")
    refs = {}
    for row in items:
        sid = Path(row["rttm_filepath"]).stem
        if sid in refs or any(digest(row[key])!=roster["recordings"][sid][key]
                              for key in ("audio_filepath","rttm_filepath","uem_filepath")):
            raise ValueError("Duplicate input or a modified original")
        if ali_release and (Path(row["audio_filepath"]).resolve() != (inputs/(sid+".flac")).resolve()
                            or digest(row["rttm_filepath"]) != mixes[sid]["reference_sha256"]):
            raise ValueError(f"Manifest diverges from checked microphones or forced alignment: {sid}")
        regions = [line.split() for line in Path(row["uem_filepath"]).read_text().splitlines()]
        if any(r[:2] != [sid,"1"] for r in regions):
            raise ValueError("Unexpected scored region ID")
        refs[sid] = (read_rttm_recording(Path(row["rttm_filepath"]),sid),
                     [[float(r[2]),float(r[3])] for r in regions])
    reports = {}
    terms = ("reference_speaker_seconds", "miss_seconds", "false_alarm_seconds", "confusion_seconds")
    for latency in LATENCIES:
        run = folder/(dataset+"_"+latency)
        score = json.loads((run/"score.json").read_text())
        if set(score["hypothesis_sha256"]) != {s+".rttm" for s in expected}:
            raise ValueError("Incomplete NeMo hypotheses")
        by_recording = {}
        for sid,(ref,uem) in refs.items():
            hyp = run/"rttm"/(sid+".rttm")
            if digest(hyp)!=score["hypothesis_sha256"][hyp.name]:
                raise ValueError("Changed native RTTM")
            m = diarization(ref,read_rttm_recording(hyp,sid),uem)
            by_recording[sid]={key:m[key] for key in (*terms,"exact_count","count_absolute_error","DER")}
        values = [sum(r[key] for r in by_recording.values()) for key in terms]
        der = 100*sum(values[1:])/values[0]
        sca = sum(r["exact_count"] for r in by_recording.values())/len(expected)
        mae = sum(r["count_absolute_error"] for r in by_recording.values())/len(expected)
        reports[latency] = dict(published_DER_percent=targets[latency], independent_DER_percent=der,
                 native_DER_percent=100*score["native_der"], dscore_DER_percent=score["dscore_DER_percent"],
                 independent_SCA_percent=100*sca, independent_count_MAE=mae,
                 native_count_metrics_match=(sca,mae)==(score["speaker_count_accuracy"],score["speaker_count_mae"]),
                 independent_minus_dscore_pp=der-score["dscore_DER_percent"],
                 native_score_sha256=digest(run/"score.json"), author_log_sha256=digest(run/"author.log"), sessions=by_recording)
    return dict(paper_sha256=digest(paper),input_receipt_sha256=digest(inputs/"input_receipt.json"),
                source_sha256=digest(__file__),meetings=sorted(expected),results=reports,
                **(dict(microphone_source_sha256=digest(ali_release), verified_headset_mix=mixes) if ali_release else {}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("inputs","folder","paper","output"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--ali-release", type=Path, help="Verify AliMeeting Near using its original acquisition receipt")
    parser.add_argument("--ali-model-card", type=Path, help="Pinned NVIDIA card with speaker-count scores")
    a=parser.parse_args()
    if a.ali_model_card and not a.ali_release:
        parser.error("--ali-model-card requires --ali-release")
    result=evaluate(a.inputs,a.folder,a.paper,a.ali_release)
    if a.ali_model_card:
        card = ali_card(a.ali_model_card)
        if any(r["published_DER_percent"] != card["latency"][k]["DER_percent"] for k,r in result["results"].items()):
            raise ValueError("Published AliMeeting Near DER differs between paper and model card")
        result["model_card"] = card
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print({k:{n:v for n,v in r.items() if n!="sessions"} for k,r in result["results"].items()})
