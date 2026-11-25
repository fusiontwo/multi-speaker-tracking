"""Compute the paper's full-recording and overlapping-speech DER from blind LibriWASN predictions."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys

from baselines.spatiospectral_diarization.paper_libriwasn import organizer_intervals, organizer_reference, setup_devices
from common.file_hash import sha256_file
from evaluation.intervals import activity_segments, by_speaker, merge
from evaluation.io import read_rttm_recording
from evaluation.metrics import diarization

PUBLISHED = {("200","compact"):(5.16,7.00), ("800","compact"):(5.00,7.08),
             ("200","distributed"):(3.79,4.19), ("800","distributed"):(3.92,5.28)}
CONDITIONS = ("0S", "0L", "OV10", "OV20", "OV30", "OV40")
TABLE1_DER = {("200","compact"):(3.52,3.81,5.34,4.93,5.57,6.89), ("800","compact"):(3.08,4.59,4.24,4.99,6.38,6.09),
              ("200","distributed"):(3.46,3.90,3.30,3.92,3.98,4.10), ("800","distributed"):(2.70,3.71,3.11,3.90,5.17,4.53)}


def scorer(folder, name, ref, hyp, regions, overlap_reference_samples=None):
    if not regions:
        return None
    paths = [folder / (name + suffix) for suffix in (".ref.rttm", ".hyp.rttm", ".uem")]
    if any("." in region.split()[0] for region in regions):
        raise ValueError("Use a dot-free file ID in both RTTM and UEM so md-eval preserves the scored region")
    if overlap_reference_samples is not None:
        covered = {region.split()[0] for region in regions}
        ref, hyp = ([t for t in turns if t.split()[1] in covered] for turns in (ref, hyp))
    for p, lines in zip(paths, [ref, hyp, regions], strict=True):
        p.write_text("\n".join(lines)+"\n")
    log = folder / (name+".log")
    if overlap_reference_samples is not None:
        native = "vendor/dscore/scorelib/md-eval-22.pl"
        with log.open("w") as stream:
            subprocess.run(["perl", native, "-af", "-r", str(paths[0]), "-s", str(paths[1]), "-u", str(paths[2]),
                            "-c", "0"], check=True, stdout=stream, stderr=subprocess.STDOUT)
        summary = log.read_text().rsplit("for ALL ***", 1)[-1]
        seconds = {}
        for term in ("SCORED SPEAKER TIME", "MISSED SPEAKER TIME", "FALARM SPEAKER TIME", "SPEAKER ERROR TIME"):
            seconds[term] = float(re.search(re.escape(term)+r"\s*=\s*([\d.]+)", summary)[1])
        denominator = seconds.pop("SCORED SPEAKER TIME")
        if abs(denominator - overlap_reference_samples/16000) > 0.000001:
            raise ValueError("Native scorer and original overlap sample counts disagree")
        return dict(DER_percent=100*sum(seconds.values())/denominator, scored_speaker_seconds=denominator,
                    error_seconds=seconds, reference_speaker_samples=overlap_reference_samples,
                    scorer_sha256=sha256_file(native), sha256={p.name:sha256_file(p) for p in [*paths,log]})
    with log.open("w") as stream:
        subprocess.run([sys.executable,"vendor/dscore/score.py","-r",str(paths[0]),"-s",str(paths[1]),"-u",str(paths[2]),
                        "--collar","0","--n_digits","6"],check=True,stdout=stream,stderr=subprocess.STDOUT)
    match = re.search(r"^\*\*\* OVERALL \*\*\*\s+([\d.]+)", log.read_text(), re.M)
    if not match:
        raise ValueError(f"Missing dscore summary for {name}")
    return dict(DER_percent=float(match[1]), sha256={p.name:sha256_file(p) for p in [*paths,log]})


def verify_inputs(source, rd, rec, tag, setup):
    sid = rd.name
    devices = setup_devices(setup)
    if rec["devices"] != devices or set(rec["inputs"]) != set(devices):
        raise ValueError(f"Wrong microphone roster for {sid}")
    observations, local_hashes, frame_counts = {}, {}, {}
    for device in devices:
        wave = source/(device+".flac")
        metadata = json.loads((source/(device+".json")).read_text())
        if (rec["inputs"][device] != metadata["original_sha256"] or sha256_file(wave) != metadata["local_sha256"]
                or metadata["sample_rate"] != 16000 or metadata["channels"] != (4 if device == "asnupb7" else 1)):
            raise ValueError(f"Changed {device} source waveform for {sid}")
        observations[device] = str(wave.resolve())
        local_hashes[device] = metadata["local_sha256"]
        frame_counts[device] = metadata["frames"]
    database = rd/"database.json"
    expected_db = {"datasets": {tag: {sid: {"audio_path": {"observation": observations}}}}}
    if json.loads(database.read_text()) != expected_db or (rd/f"diarization_targets_{tag}.rttm").read_bytes() != b"":
        raise ValueError(f"Missing unannotated waveform-only inference for {sid}")
    csv = source/"vad.csv"
    vad = json.loads((source/"vad.json").read_text())
    if (sha256_file(csv) != vad["original_sha256"] or rec["annotation_sha256"] != vad["original_sha256"]
            or (rd/"reference.rttm").read_bytes() != organizer_reference(csv, sid)):
        raise ValueError(f"Reference differs from organizer sample intervals for {sid}")
    outputs = {"reference.rttm", *(f"diarization_estimates_{stage}_{tag}.rttm" for stage in ("mm","wo_mm","spattial"))}
    if set(rec["outputs"]) != outputs or any(sha256_file(rd/name) != rec["outputs"][name] for name in outputs):
        raise ValueError(f"Changed estimated stage or reference for {sid}")
    return frame_counts[devices[0]], dict(waveform_sha256=local_hashes, database_sha256=sha256_file(database),
                                       annotation_sha256=vad["original_sha256"])


def overlap_samples(csv, frames):
    turns = [dict(speaker=s, start=a, end=b) for s, a, b in organizer_intervals(csv)]
    region = [(0, frames)]
    active = [(a, b, len(speakers)) for a, b, speakers in activity_segments(by_speaker(turns, region), region)
              if len(speakers) >= 2]
    return merge((a,b) for a,b,_ in active), sum((b-a)*n for a,b,n in active)


def score(audio, base, dest, full, condition=None):
    room, setup = base.parent.name, base.name
    paper = PUBLISHED[(room,setup)]
    roster = set(json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"])
    ready = {f.parent.name for f in base.glob("*/complete.json")}
    if not ready or not ready <= roster or (full and ready != roster):
        raise ValueError(f"Incomplete LibriWASN cohort {room}/{setup}: {len(ready)} of {len(roster)}")
    if condition:
        release = Path("results/audit_16/confirm_20261125/libriwasn/source_roster.json")
        archive = f"LibriWASN_{room}_{condition}.zip"
        index = json.loads(release.read_text())
        expected = set(index["archives"][archive]["meetings"])
        if index["record"] != 10952434 or len(expected) != 10 or not expected <= ready:
            raise ValueError(f"Require every recording in {archive}")
        ready = expected
    dest.mkdir(parents=True, exist_ok=True)
    blocks = defaultdict(lambda: [[],[],[],[]])
    receipts, verified_inputs = {}, {}
    overlap_reference_samples = 0
    independent_terms = {}
    for sid in sorted(ready):
        rd = base/sid
        rec = json.loads((rd/"complete.json").read_text())
        if (rec["dataset"],rec["meeting"],rec["setup"],rec["blind"]) != ("libriwasn"+room,sid,setup,True):
            raise ValueError(f"Wrong prediction for {sid}")
        source = audio/room/sid
        if condition and any(json.loads((source/(name+".json")).read_text())["archive"] != archive
                             for name in [*setup_devices(setup), "vad"]):
            raise ValueError(f"Waveform or VAD belongs to a different published condition for {sid}")
        frames, verified_inputs[sid] = verify_inputs(source, rd, rec, "libriwasn"+room, setup)
        tag = "recording_" + str(sorted(roster).index(sid)).zfill(3)
        files = [rd/"reference.rttm", rd/f"diarization_estimates_mm_libriwasn{room}.rttm"]
        turns = [read_rttm_recording(p,sid) for p in files]
        if condition:
            metrics = diarization(*turns, [(0, frames/16000)])
            independent_terms[sid] = {k:metrics[k] for k in ("reference_speaker_seconds", "miss_seconds",
                                                              "confusion_seconds", "false_alarm_seconds")}
        ov, reference_samples = overlap_samples(source/"vad.csv", frames)
        overlap_reference_samples += reference_samples
        for group in ("all", sid.split("_session")[0]):
            rows = blocks[group]
            for lines, speech in zip(rows[:2], turns, strict=True):
                lines.extend(f"SPEAKER {tag} 1 {r['start']:.7f} {r['end']-r['start']:.7f} <NA> <NA> {r['speaker']} <NA> <NA>" for r in speech)
            rows[2].append(f"{tag} 1 0 {frames/16000:.7f}")
            rows[3].extend(f"{tag} 1 {lo/16000:.7f} {hi/16000:.7f}" for lo,hi in ov)
        receipts[sid] = sha256_file(rd/"complete.json")
    result = {}
    for name,(ref,hyp,regions,ov) in blocks.items():
        full_score = scorer(dest, name, ref, hyp, regions)
        result[name] = dict(full=full_score)
        if name=="all":
            result[name]["overlap"] = scorer(dest,name+"_overlap",ref,hyp,ov,overlap_reference_samples)
    complete = ready == roster
    out = dict(meetings=len(ready), expected=60, complete=complete, room=room, setup=setup,
               paper_full_and_overlap=list(paper), results=result, prediction_receipts=receipts, verified_inputs=verified_inputs)
    if complete:
        out["difference_pp"] = [result["all"][k]["DER_percent"] - p for k,p in zip(("full","overlap"),paper,strict=True)]
    if condition:
        target = TABLE1_DER[(room, setup)][CONDITIONS.index(condition)]
        totals = {k:sum(t[k] for t in independent_terms.values()) for k in next(iter(independent_terms.values()))}
        denominator = totals.pop("reference_speaker_seconds")
        out["published_condition"] = dict(condition=condition, meetings=len(ready), archive=archive,
                                          source_roster_sha256=sha256_file(release), paper_DER=target,
                                          independently_scored_DER=100*sum(totals.values())/denominator,
                                          per_recording_seconds=independent_terms,
                                          difference_pp=result["all"]["full"]["DER_percent"]-target)
    (dest/"score.json").write_text(json.dumps(out,indent=2)+"\n")
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("audio","predictions","out"):
        p.add_argument(key,type=Path)
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--complete",action="store_true")
    scope.add_argument("--condition",choices=CONDITIONS,help="Require all ten original recordings in one Table 1 column")
    a=p.parse_args()
    summary=score(a.audio,a.predictions,a.out,a.complete,a.condition)
    print(summary["meetings"],summary["results"]["all"],flush=True)
