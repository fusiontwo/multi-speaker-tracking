"""Trace each AMI recording from the published WAV through the decoder's normalized transcripts to word errors."""
import argparse
from collections import Counter
import csv
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import sys

import meeteval
import yaml

from dicow_runs import base, cuts, reference_path, root, verify_run

parser = argparse.ArgumentParser()
parser.add_argument("channel", choices=("ihm", "sdm"))
parser.add_argument("turns", choices=("oracle", "diar"))
parser.add_argument("--session", help="Audit just one complete raw decode.")
parser.add_argument("--repeat", action="store_true")
args = parser.parse_args()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def roster(channel):
    suffix = "ihm-mix" if channel == "ihm" else "sdm"
    manifest = reference_path(f"ami/ami-{suffix}_cutset_test")
    rows = {r["recording"]["id"].removeprefix(suffix + "_"): r for r in cuts(manifest)}
    assert len(rows) == 16
    return manifest, rows


def turns(cut):
    fields = ("start", "duration", "speaker", "text", "alignment")
    return Counter(json.dumps([s[key] for key in fields], sort_keys=True) for s in cut["supervisions"])


reference, expected = roster(args.channel)
other_reference, other = roster("sdm" if args.channel == "ihm" else "ihm")
assert expected.keys() == other.keys()
assert all(turns(cut) == turns(other[session]) for session, cut in expected.items())
scorer_env = root / "env" / ("dicow-paper" if args.repeat else "dicow-independent")
assert Path(sys.prefix).samefile(scorer_env)
model = json.loads((base / "locks/hub.json").read_text())["dicow"]
release = model["revision"]
weights = root / "models/dicow/model.safetensors"
weights_sha = digest(weights)
assert weights_sha == model["files"][weights.name]["sha256"]
source = json.loads((base / "locks/sources.json").read_text())["ts-asr"]["commit"]
environment = "dicow-independent" if args.repeat else "dicow-paper"
run = (f"dicow-independent-ami-{args.channel}-{args.turns}" if args.repeat
       else f"dicow-ami-{args.channel}-{args.turns}-ctc")
folder = root / "outputs" / run
complete = None
if args.session:
    assert args.session in expected
else:
    complete = verify_run(folder, reference, 16, environment, args.turns == "diar")
    assert complete is not None, f"Missing complete raw run {run}"

files = json.loads((base / "evidence/inputs/ami-recordings.json").read_text())
locked = {f["session"]: f for f in files if f["channel"] == args.channel}
assert locked.keys() == expected.keys()
fields = ("errors", "length", "insertions", "deletions", "substitutions",
          "missed_speaker", "falarm_speaker", "scored_speaker")
rows = {}
for receipt in sorted(folder.glob("group-*/attempt-*/completed.json")):
    attempt = receipt.parent
    cut, = cuts(attempt / "reference.jsonl.gz")
    session_id = cut["recording"]["id"]
    session = session_id.split("_", 1)[1]
    if args.session and session != args.session:
        continue
    assert session not in rows and cut == expected[session]
    recording = cut["recording"]
    audio = Path(recording["sources"][0]["source"])
    raw_sha = digest(audio)
    assert raw_sha == locked[session]["sha256"] and recording["num_samples"] == locked[session]["frames"]
    meta = json.loads(receipt.read_text())
    report = attempt / meta["report"]
    assert digest(report) == meta["sha256"]
    runtime = json.loads((attempt / "decode/runtime.json").read_text())
    assert runtime["weights"] == release and runtime["git"] == source
    assert runtime["python"] == str(root / "env" / environment / "bin/python")
    config_file, = (attempt / "decode/outputs").glob("*/*/.hydra/config.yaml")
    config = yaml.safe_load(config_file.read_bytes())
    assert config["training"]["decode_only"] and not config["training"]["do_train"]
    assert config["training"]["generation_num_beams"] == 5 and config["decoding"]["decoding_ctc_weight"] == 0.2
    assert Path(config["model"]["whisper_model"]) == weights.parent
    assert config["data"]["eval_cutsets"] == [str(attempt / "reference.jsonl.gz")]
    if args.turns == "diar":
        assert config["data"]["eval_diar_cutsets"] == [str(attempt / "diarization.jsonl.gz")]
    else:
        assert not config["data"].get("eval_diar_cutsets")
    with report.open() as stream:
        native, = csv.DictReader(stream)
    assert native["session_id"] == session_id
    output = report.parent / "wer" / session_id
    ref, hyp = output / "ref.json", output / "tcp_wer_hyp.json"
    ref_segments = meeteval.io.load(ref)
    hyp_segments = meeteval.io.load(hyp)
    if len(hyp_segments) == 0:
        hyp_segments = meeteval.io.SegLST([dict(session_id=session_id, start_time=Decimal(0),
                                                end_time=Decimal(0), speaker="", words="")])
    row = dict(wav=audio.name, wav_sha256=raw_sha, frames=locked[session]["frames"], config_sha256=digest(config_file),
               reference_sha256=digest(ref), hypothesis_sha256=digest(hyp), native_csv_sha256=meta["sha256"])
    for metric, scorer, options in (("tcp", meeteval.wer.tcpwer, {"collar": 5}), ("cp", meeteval.wer.cpwer, {})):
        result = scorer(reference=ref_segments, hypothesis=hyp_segments, **options)[session_id]
        values = {field: int(getattr(result, field)) for field in fields}
        assert values == {field: int(native[f"{metric}_{field}"]) for field in fields}
        assert math.isclose(result.error_rate, float(native[f"{metric}_wer"]), abs_tol=1e-12)
        row[metric] = values
    rows[session] = row
assert set(rows) == ({args.session} if args.session else set(expected))
totals = {}
for metric in ("tcp", "cp"):
    stats = {f: sum(r[metric][f] for r in rows.values()) for f in fields}
    totals[metric] = dict(**stats, wer_percent=100 * stats["errors"] / stats["length"])
if complete is not None:
    assert math.isclose(totals["tcp"]["wer_percent"], complete, abs_tol=1e-9)
identity = f"{run}-" + (args.session or "all") + "-word-errors.json"
data = dict(run=run, recordings=len(rows), reference_roster_size=len(expected),
            cross_channel_matching_supervisions=sum(len(c["supervisions"]) for c in expected.values()),
            manifest_sha256=digest(reference), other_channel_manifest_sha256=digest(other_reference),
            checkpoint_revision=release, weights_sha256=weights_sha, source_commit=source, scorer_environment=str(scorer_env),
            tcp_collar_seconds=5, totals=totals, rows=rows)
target = base / "evidence/inputs" / identity
temp = target.with_suffix(".tmp")
temp.write_text(json.dumps(data, indent=2) + "\n")
temp.replace(target)
print(identity, len(rows), totals, flush=True)
