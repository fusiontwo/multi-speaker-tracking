"""Compare the full AMI SDM output and raw waveform identity of two inference processes."""

import argparse
import hashlib
import json
from pathlib import Path

from common.file_hash import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("waves", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--asr", action="store_true")
    args = parser.parse_args()
    roster = {r["session"]: r for r in json.loads(Path("docs/rebuild/ami_sdm.json").read_text())}
    for path in (args.first, args.second):
        if {p.stem for p in path.glob("*.json")} != set(roster) or len(roster) != 16:
            raise ValueError(f"Expected exactly the 16 AMI SDM recordings in {path}")
    fields = ("timed_streams", "streams", "tokenizer_streams", "decoder", "target_batch",
              "dtype", "num_beams", "ctc_weight", "model_sha256", "mask_precision") if args.asr else ("segments",)
    rows = {}
    for sid, source in sorted(roster.items()):
        sha = sha256_file(args.waves / (sid + ".wav"))
        if sha != source["original_sha256"]:
            raise ValueError(f"Original waveform differs in {sid}")
        evidence = []
        for directory in (args.first, args.second):
            path = directory / (sid + ".json")
            obj = json.loads(path.read_text())
            if obj["source_sha256" if args.asr else "audio_sha256"] != sha:
                raise ValueError(f"Prediction for another waveform at {path}")
            value = {key: obj[key] for key in fields}
            data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
            evidence.append(dict(path=str(path), sha256=sha256_file(path),
                                 output_sha256=hashlib.sha256(data).hexdigest(),
                                 inference_settings=obj.get("inference_settings")))
        rows[sid] = dict(audio_sha256=sha, equal=evidence[0]["output_sha256"] == evidence[1]["output_sha256"],
                         runs=evidence)
    result = dict(compared=list(fields), matching=sum(r["equal"] for r in rows.values()), recordings=rows)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()
