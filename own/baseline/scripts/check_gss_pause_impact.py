"""Measure the complete LibriCSS score when segments with undefined energy-based pause splits are omitted."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from common.file_hash import sha256_file
from scripts.reproduce_libricss_gss import independent_counts


def evaluate(manifest, scored, separation, decoder):
    original = json.loads(scored.read_text())
    roster = {r["session"]:r for r in original["sessions"]}
    wave = {r["session"]:Path(r["recordings"][0]["audio_paths"][0])
            for r in map(json.loads, manifest.read_text().splitlines()) if r["dataset"]=="libricss"}
    registered = json.loads(Path("configs/libricss_test_roster.json").read_text())["sessions"]
    if not original["complete"] or len(roster)!=60 or set(registered)!=set(roster) or set(wave)!=set(roster):
        raise ValueError("Expected all 60 registered LibriCSS meetings")
    words = baseline = omitted = affected = segments = 0
    cases = []
    receipts = {}
    for sid, meeting in roster.items():
        transcript = decoder/(sid+".json")
        sep = separation/sid/"receipt.json"
        hyp = json.loads(transcript.read_text())
        acoustic = json.loads(sep.read_text())
        ref = wave[sid].parents[1]/"transcription/meeting_info.txt"
        if (sha256_file(transcript)!=meeting["sha256"] or sha256_file(sep)!=hyp["gss_receipt_sha256"]
                or sha256_file(ref)!=hyp["reference_sha256"] or acoustic["audio_sha256"]!=sha256_file(wave[sid])
                or (sid,sid)!=(acoustic["session"],hyp["session"])):
            raise ValueError(f"Unmatched reference, audio or decoding: {sid}")
        files = sorted(acoustic["segments"], key=lambda x:x["start"])
        frame_order = lambda rows: [(r["speaker"],r["start"]) for r in rows]
        if frame_order(files)!=frame_order(hyp["segments"]) or len(files)!=meeting["segments"]:
            raise ValueError(f"Missing or reordered separated segment: {sid}")
        invalid_windows = set()
        for segment in files:
            path = sep.parent/segment["file"]
            if sha256_file(path)!=segment["sha256"]:
                raise ValueError(f"Changed separated audio: {path}")
            if sf.info(path).frames > 192000:
                samples, _ = sf.read(path)
                if np.count_nonzero(abs(samples)>.001)<1024:
                    invalid_windows.add(segment["file"])
        failed = {r["file"]:r for r in hyp.get("pause_split_fallbacks", [])}
        if invalid_windows!=set(failed):
            raise ValueError(f"Audio-defined exceptions differ from decoder output: {sid}")
        errors_full = independent_counts(ref,hyp["segments"])[:2]
        if errors_full != (meeting["words"],meeting["errors"]):
            raise ValueError(f"Independent cpWER mismatch: {sid}")
        errors_after = errors_full[1]
        segments += len(hyp["segments"])
        if failed:
            keep, verified = [], []
            for s, decoded in zip(files,hyp["segments"],strict=True):
                if s["file"] not in failed:
                    keep.append(decoded)
                    continue
                path = sep.parent/s["file"]
                audio,sr = sf.read(path)
                active = int(np.count_nonzero(abs(audio)>.001))
                if (sha256_file(path)!=s["sha256"] or sr!=16000 or len(audio)!=failed[s["file"]]["samples"]
                        or active!=failed[s["file"]]["samples_above_upstream_threshold"] or not 0<active<1024):
                    raise ValueError(f"Pause-split exception differs: {path}")
                verified.append(dict(file=s["file"], samples=len(audio), above_threshold=active,
                                     recognized_text=decoded["text"], sha256=s["sha256"]))
            if set(r["file"] for r in verified)!=set(failed):
                raise ValueError("A reported failure has no decoded waveform")
            count,errors_after,_ = independent_counts(ref,keep)
            if count != errors_full[0]:
                raise ValueError("Reference denominator changed")
            affected += errors_full[1]
            cases.append(dict(meeting=sid,words=count,original_errors=errors_full[1],
                              errors_omitting_segments=errors_after,segments=verified))
        words += errors_full[0]
        baseline += errors_full[1]
        omitted += errors_after
        receipts[sid] = dict(hypothesis_sha256=meeting["sha256"], separation_sha256=hyp["gss_receipt_sha256"],
                             reference_sha256=hyp["reference_sha256"], errors=errors_full[1])
    if (words, baseline)!=(original["words"], original["errors"]):
        raise ValueError("Complete corpus counts changed")
    return dict(meetings=len(roster), segments=segments, affected_meetings=cases, words=words,
                original_errors=baseline, errors_omitting_fallback_segments=omitted,
                original_cpWER_percent=100*baseline/words, omission_cpWER_percent=100*omitted/words,
                errors_in_affected_meetings=affected,
                floor_if_both_affected_meetings_were_perfect_percent=100*(baseline-affected)/words,
                assumption="All other meetings and the full reference denominator are fixed.",
                registered_score_sha256=sha256_file(scored), receipts=receipts)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ("manifest", "scored", "separation", "decoder", "output"):
        parser.add_argument(arg,type=Path)
    a=parser.parse_args()
    result=evaluate(a.manifest,a.scored,a.separation,a.decoder)
    with a.output.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
    print({k:v for k,v in result.items() if k not in ("receipts","affected_meetings")})
