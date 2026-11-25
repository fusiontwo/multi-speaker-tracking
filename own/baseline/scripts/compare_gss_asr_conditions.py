"""Compare completed LibriCSS decodes on the same recordings before pooling different GSS settings."""
import argparse
import json
from pathlib import Path

from evaluation.io import digest
from scripts.reproduce_libricss_gss import independent_counts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--condition", nargs=3, action="append", metavar=("NAME", "GSS", "ASR"), required=True)
    p.add_argument("--verify-waveforms", action="store_true", help="Read and re-hash every scored GSS segment")
    p.add_argument("--compare-devices",action="store_true",
                   help="Compare two recognizer devices on the identical signed separation")
    args = p.parse_args()
    meetings = {r["session"]: r for r in map(json.loads, args.manifest.open()) if r["dataset"]=="libricss"}
    roster = set(json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"])
    if meetings.keys() != roster or len(roster) != 60:
        raise ValueError("LibriCSS manifest does not match the canonical split")
    paths = {name: (Path(gss),Path(asr)) for name,gss,asr in args.condition}
    if len(paths) < 2 or len(paths)!=len(args.condition):
        raise ValueError("Provide distinct GSS conditions")
    if args.compare_devices and len(paths)!=2:
        raise ValueError("A device replay requires exactly two runs")
    ready = {name:({json.loads(asr.read_text())["session"]} if asr.is_file()
                   else {f.stem for f in asr.glob("*.json")}) for name,(_,asr) in paths.items()}
    if any(ids-roster for ids in ready.values()):
        raise ValueError("Unexpected ASR outputs")
    shared = sorted(set.intersection(*ready.values()))
    if not shared:
        raise ValueError("No paired completed recordings")
    results = {}
    device_replays = {}
    for sid in shared:
        wave = Path(meetings[sid]["recordings"][0]["audio_paths"][0])
        ref = wave.parents[1]/"transcription/meeting_info.txt"
        expected_ref = digest(ref)
        original_input = digest(wave)
        results[sid] = {}
        signatures = set()
        device_outputs={}
        for name,(gss,asr) in paths.items():
            src = asr if asr.is_file() else asr/(sid+".json")
            sepfile = gss/sid/"receipt.json"
            row, sep = json.loads(src.read_text()), json.loads(sepfile.read_text())
            if sep["session"]!=sid or row["session"]!=sid or sep["audio_sha256"]!=original_input or row["reference_sha256"]!=expected_ref or row["gss_receipt_sha256"]!=digest(sepfile):
                raise ValueError(f"Unmatched sources for {name}/{sid}")
            timeline=[(v["speaker"],v["start"]) for v in sorted(sep["segments"],key=lambda v:v["start"])]
            if timeline!=[(v["speaker"],v["start"]) for v in row["segments"]]:
                raise ValueError(f"Changed GSS segment order for {name}/{sid}")
            if args.verify_waveforms and any(digest(sepfile.parent/v["file"])!=v["sha256"] for v in sep["segments"]):
                raise ValueError(f"Different waveform for {name}/{sid}")
            signatures.add((sep["mask_sha256"], (digest(sepfile) if args.compare_devices else row["recognition_device"]), row["asr_archive_sha256"],
                            row["normalization"], row["configuration"], row["torch_version"]))
            if args.compare_devices:
                device_outputs[row["recognition_device"]]=row["segments"]
            words,errors,_ = independent_counts(ref,row["segments"])
            if (words,errors) != (row["words"],row["errors"]):
                raise ValueError(f"Native scorer mismatch for {name}/{sid}")
            results[sid][name] = dict(words=words, errors=errors, asr_sha256=digest(src),
                                      gss_sha256=digest(sepfile), beamformer=sep.get("beamformer","segment"),
                                      initialization=sep.get("initialization","time"),
                                      activity_framing=sep.get("activity_framing","center"),segments=len(timeline),
                                      recognition_device=row["recognition_device"])
        if len(signatures)!=1:
            raise ValueError("Diarization, decoder, device or normalization differs across paired GSS outputs")
        if args.compare_devices:
            if device_outputs.keys()!={"cpu","cuda"}:
                raise ValueError("Expected one CPU and one CUDA recognizer")
            device_replays[sid]=dict(segments=len(device_outputs["cpu"]),identical_text=sum(
                a["text"]==b["text"] for a,b in zip(device_outputs["cpu"],device_outputs["cuda"],strict=True)))
    summary = {}
    for name in paths:
        words = sum(row[name]["words"] for row in results.values())
        errors = sum(row[name]["errors"] for row in results.values())
        summary[name] = dict(words=words,errors=errors,cpWER_percent=100*errors/words)
    strata = {}
    for condition in sorted({sid.split("_session")[0] for sid in roster}):
        ids = [sid for sid in shared if sid.split("_session")[0]==condition]
        if not ids:
            continue
        scores = {}
        for name in paths:
            errors = sum(results[sid][name]["errors"] for sid in ids)
            words = sum(results[sid][name]["words"] for sid in ids)
            scores[name] = dict(errors=errors,words=words,cpWER_percent=100*errors/words)
        strata[condition] = dict(paired=len(ids),registered=sum(sid.split("_session")[0]==condition for sid in roster),
                                 scores=scores)
    args.output.write_text(json.dumps(dict(complete=len(shared)==len(roster), expected=len(roster), paired=len(shared),
        coverage={k:len(v) for k,v in ready.items()}, summary=summary, by_overlap=strata,
        verified_waveform_hashes=args.verify_waveforms, per_session=results,
        **({"device_replays":device_replays} if args.compare_devices else {})),indent=2)+"\n")


if __name__ == "__main__":
    main()
