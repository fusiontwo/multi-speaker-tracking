"""Freeze synchronized release utterances and official speaker/text identities before recognition."""
import argparse
import csv
import json
from pathlib import Path

import soundfile as sf

from common.file_hash import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sessions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--entire-release", action="store_true")
    args = parser.parse_args()
    rows = []
    all_sessions = [r for r in map(json.loads,args.sessions.open()) if r["dataset"]=="libricss"]
    if len(all_sessions)!=60 or len({r["session"] for r in all_sessions})!=60:
        raise ValueError("Expected the release's sixty unique recordings")
    test_sources={u["source_utterance_id"] for s in all_sessions if s["split"]=="test" for u in s["utterances"]}
    excluded=[]
    for session in sorted(all_sessions, key=lambda s:s["session"]):
        sid, split = session["session"], session["split"]
        if split != ("dev" if "_session0_" in sid else "test"):
            raise ValueError("Unexpected development partition")
        if not args.entire_release and split=="test" and "_session1_" not in sid:
            continue
        record = Path(session["recordings"][0]["audio_paths"][0]).parent
        folder = record.parent/"transcription"
        info = list(csv.DictReader((folder/"meeting_info.txt").open(),delimiter="\t"))
        texts = (folder/"utterance_transcription.txt").read_text().splitlines()
        if len(info)!=len(texts) or len(info)!=len(session["utterances"]):
            raise ValueError("Mismatched release utterances")
        for i, (turn, line) in enumerate(zip(info,texts,strict=True)):
            if not args.entire_release and i>=2:
                break
            name, words = line.split("\t",1)
            path = record/"utterances"/name
            if args.entire_release and split=="dev" and turn["utterance_id"] in test_sources:
                excluded.append(dict(session=sid,source_id=turn["utterance_id"],index=i))
                continue
            wav = sf.info(path)
            if (name!=f"utterance_{i}.wav" or wav.channels!=7 or wav.samplerate!=16000
                    or words.split()!=turn["transcription"].split()
                    or turn["utterance_id"]!=session["utterances"][i]["source_utterance_id"]):
                raise ValueError(f"Release text, source or waveform disagreement in {sid}/{i}")
            rows.append(dict(id=f"{sid}/{i}", group=session["leakage_group"], session=sid, split=split,
                             speaker=turn["speaker"], source_id=turn["utterance_id"], path=str(path),
                             audio_sha256=sha256_file(path), frames=wav.frames, reference=words,
                             annotation_sha256=sha256_file(folder/"meeting_info.txt")))
    if not args.entire_release and len(rows)!=24:
        raise ValueError("Expected twelve utterances per partition")
    with args.output.open("x") as f:
        json.dump(dict(dataset="LibriCSS", channels=7, sample_rate=16000, subset_size=2,
                       max_lag_samples=12, scope="entire release test; dev calibration excludes original speech replayed in test" if args.entire_release else
                       "first two release utterances in sessions 0 (dev) and 1 (test), all six conditions",
                       rows=rows, **({"excluded_calibration":excluded} if args.entire_release else {})), f, indent=2)


if __name__ == "__main__":
    main()
