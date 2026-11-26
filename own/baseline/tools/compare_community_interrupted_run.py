"""Compare preserved native benchmark outputs on the common recordings of two raw runs."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from pyannote.core import Annotation
from pyannote.database.util import load_rttm, load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

from diarization_score_files import community_score_file

base = Path(__file__).resolve().parents[1]
outputs = (base / ".artifacts/outputs").resolve()
parser = argparse.ArgumentParser()
parser.add_argument("interrupted")
parser.add_argument("completed")
parser.add_argument("output", type=Path)
args = parser.parse_args()
earlier, later = (outputs / name for name in (args.interrupted, args.completed))


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def timeline_by_speaker(annotation):
    speakers = defaultdict(list)
    for segment, _, label in annotation.itertracks(yield_label=True):
        speakers[label].append((segment.start, segment.end))
    return sorted(sorted(timeline) for timeline in speakers.values())


preserved = read(earlier / "interrupted.json")
assert community_score_file(later)
configs = [read(p / "protocol.json") for p in (earlier, later)]
for key in ("source_commit", "benchmark_sha256", "mode", "pilot", "records", "metric",
            "num_speakers", "optimize", "registry_sha256", "uem_sha256"):
    assert configs[0][key] == configs[1][key], key
for p in (earlier, later):
    assert sha(p / "protocol/test.uem") == configs[0]["uem_sha256"]
    assert sha(p / "protocol/database.yml") == configs[0]["registry_sha256"]
regions = load_uem(later / "protocol/test.uem")
records = {r["uri"]: r for r in read(later / "recordings.json")}
retained = preserved["files"]
paths = sorted(Path(f) for f in retained if f.endswith(".rttm"))
assert len(paths) == preserved["completed_rttms"]
metrics = [DiarizationErrorRate(), DiarizationErrorRate()]
rows, counts = [], Counter()
for rel in paths:
    uid = rel.stem
    r = records[uid]
    assert r["observation_file"] == str(rel)
    ref = earlier / "protocol/truth" / (uid + ".rttm")
    assert sha(ref) == r["reference_sha256"] == sha(later / "protocol/truth" / ref.name)
    ref_ann = load_rttm(ref).get(uid, Annotation(uri=uid))
    audio, = (earlier / "protocol/audio").glob(uid + ".*")
    assert sha(audio) == r["input_sha256"] == sha(Path(r["source"]))
    hashes = [sha(p / rel) for p in (earlier, later)]
    assert hashes == [retained[str(rel)], r["output_sha256"]]
    json_rel = rel.parent.parent / "json" / (uid + ".json")
    json_hashes = [sha(p / json_rel) for p in (earlier, later)]
    assert json_hashes[0] == retained[str(json_rel)]
    annotations = [load_rttm(p / rel).get(uid, Annotation(uri=uid)) if (p / rel).stat().st_size
                   else Annotation(uri=uid) for p in (earlier, later)]
    scores = [m(ref_ann, a, uem=regions[uid], detailed=True) for m, a in zip(metrics, annotations)]
    equal = dict(rttm=hashes[0] == hashes[1], release_json=json_hashes[0] == json_hashes[1],
                 speaker_timelines=timeline_by_speaker(annotations[0]) == timeline_by_speaker(annotations[1]))
    counts.update(equal)
    rows.append(dict(uri=uid, input_sha256=r["input_sha256"], reference_sha256=r["reference_sha256"],
                     rttm_sha256=hashes, release_json_sha256=json_hashes, equal=equal, components=scores))
values = [100 * abs(m) for m in metrics]
report = dict(runs=[earlier.name, later.name], devices=[c["device"] for c in configs], shared_recordings=len(rows),
              full_split=configs[0]["records"], identical=dict(counts), rounded_DER_percent=values,
              later_minus_earlier_pp=values[1] - values[0], rows=rows)
args.output.write_text(json.dumps(report, indent=2) + "\n")
print({k:v for k,v in report.items() if k != "rows"}, flush=True)
