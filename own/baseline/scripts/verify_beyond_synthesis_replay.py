"""Compare the independent EEND synthesis for every scene in an earlier corpus."""
import argparse
import hashlib
import json
from pathlib import Path

from common.file_hash import sha256_file


def labels(folder):
    speaker = dict(row.split() for row in (folder/"utt2spk").read_text().splitlines())
    rows = [row.split() for row in (folder/"segments").read_text().splitlines()]
    if {uid for uid, *_ in rows} != set(speaker) or len(rows) != len(speaker):
        raise ValueError("Different segment and speaker rosters")
    return sorted((speaker[uid], start, end) for uid, _, start, end in rows)


def compare(original, replay):
    roster = original/"scenes.jsonl"
    receipt = json.loads((original/"complete.json").read_text())
    if sha256_file(roster) != receipt["index_sha256"]:
        raise ValueError("Original scene index changed")
    scenes = {}
    for line in roster.read_text().splitlines():
        old = json.loads(line)
        key = old["scene"]
        left, right = original/key, replay/key
        if key in scenes:
            raise ValueError("Duplicate original scene")
        files = [key+".wav", "author_random_plan.json", "render.scp", "source_segments.jsonl"]
        hashes = {f:sha256_file(left/f) for f in files}
        if (hashes[key+".wav"] != old["wav_sha256"] or hashes["source_segments.jsonl"] != old["source_segments_sha256"]
                or any(sha256_file(right/f) != h for f,h in hashes.items())):
            raise ValueError(f"Mixture, source recipe or annotation changed in {key}")
        turns = labels(left)
        if turns != labels(right) or len(turns) != old["turns"]:
            raise ValueError(f"Different speaker or frame times in {key}")
        canonical = hashlib.sha256(json.dumps(turns).encode()).hexdigest()
        scenes[key] = dict(identical_file_sha256=hashes, turns=len(turns), speaker_clock_sha256=canonical)
    if len(scenes) != receipt["scenes"] or not scenes:
        raise ValueError("Incomplete scene roster")
    return dict(comparison="Original 8-scene study and the first replica of expanded generation. Kaldi embeds output directories in row IDs, so align the utterance-to-speaker tables and exact time strings.", scenes=scenes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "replay", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    result = compare(args.original, args.replay)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
