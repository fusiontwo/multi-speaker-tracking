"""Validate exact annotation and DER components against the official score produced during raw inference."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

from diarization_score_files import community_score_file

base = Path(__file__).resolve().parents[1]
root = (base / ".artifacts").resolve()
parser = argparse.ArgumentParser()
parser.add_argument("run")
parser.add_argument("output", type=Path)
parser.add_argument("--control", help="Compare with the original observer-free raw run on the same inputs.")
parser.add_argument("--compare-rttm", action="store_true", help="Measure timestamp serialization differences on the same raw output.")
args = parser.parse_args()
run = root / "outputs" / args.run
control = root / "outputs" / args.control if args.control else None


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def official(folder):
    # The general publication table accepts full splits only. This audit also accepts a declared pilot.
    if not read(folder / "protocol.json")["pilot"]:
        assert community_score_file(folder)
    score = read(folder / "score.json")
    assert sha(folder / score["official_csv"]) == score["csv_sha256"] and score["in_memory"]
    return score


published = official(run)
records = read(run / "recordings.json")
if control:
    previous = official(control)
    assert previous["csv_sha256"] == published["csv_sha256"]
    controls = {r["uri"]: r for r in read(control / "recordings.json")}
    assert set(controls) == {r["uri"] for r in records}
regions = load_uem(run / "protocol/test.uem")
metric = DiarizationErrorRate()
serialized = DiarizationErrorRate()
rows = []
for record in records:
    uri = record["uri"]
    ref = run / "protocol/truth" / (uri + ".rttm")
    detail = run / "native-details" / (uri + ".json")
    assert sha(ref) == record["reference_sha256"] and sha(Path(record["source"])) == record["input_sha256"]
    assert sha(detail) == record["unrounded_annotation_and_score_sha256"]
    assert sha(run / record["observation_file"]) == record["output_sha256"]
    if control:
        for key in ("reference_sha256", "input_sha256", "output_sha256"):
            assert record[key] == controls[uri][key]
        assert sha(control / controls[uri]["observation_file"]) == record["output_sha256"]
    observed = read(detail)
    hypothesis = Annotation(uri=uri)
    for start, end, track, label in observed["segments"]:
        hypothesis[Segment(start, end), track] = label
    reference = load_rttm(ref).get(uri, Annotation(uri=uri))
    actual = metric(reference, hypothesis, uem=regions[uri], detailed=True)
    assert actual == observed["components"], (uri, actual, observed["components"])
    row = dict(uri=uri, segments=len(observed["segments"]), trace_sha256=sha(detail),
               native_components=actual, input_sha256=record["input_sha256"])
    if export := observed.get("distinct_speaker_rttm"):
        path = detail.with_name(uri + ".distinct-speakers.rttm")
        assert path.name == export["file"] and sha(path) == export["sha256"]
        labels = hypothesis.labels()
        assert len(labels) > len(set(map(str, labels)))
        mapping = {}
        original_lines = hypothesis.to_rttm().splitlines()
        fixed_lines = path.read_text().splitlines()
        for segment, line, fixed in zip(observed["segments"], original_lines, fixed_lines, strict=True):
            fields, corrected = line.split(), fixed.split()
            label = segment[-1]
            assert fields[:7] == corrected[:7] and fields[8:] == corrected[8:]
            assert mapping.setdefault(label, corrected[7]) == corrected[7]
        assert len(mapping) == len(set(mapping.values())) == len(labels)
        restored = load_rttm(path)[uri]
        assert len(restored.labels()) == len(labels)
        row["distinct_speaker_rttm"] = dict(sha256=export["sha256"], speakers=len(labels),
            components=DiarizationErrorRate()(reference, restored, uem=regions[uri], detailed=True))
    if args.compare_rttm:
        rttm = run / record["observation_file"]
        rounded = load_rttm(rttm).get(uri, Annotation(uri=uri)) if rttm.stat().st_size else Annotation(uri=uri)
        row["rttm_components"] = serialized(reference, rounded, uem=regions[uri], detailed=True)
    rows.append(row)
der = 100 * abs(metric)
assert math.isclose(der, published["DER_percent"], abs_tol=1e-10, rel_tol=0)
result = dict(run=args.run, control=args.control, recordings=len(rows), DER_percent=der,
              official_csv_sha256=published["csv_sha256"], rows=rows)
if args.compare_rttm:
    result["serialized_rttm_DER_percent"] = 100 * abs(serialized)
    result["serialized_minus_native_pp"] = result["serialized_rttm_DER_percent"] - der
args.output.write_text(json.dumps(result, indent=2) + "\n")
print(args.run, len(rows), der, flush=True)
