"""Compare two original single-microphone recordings of each NOTSOFAR meeting with its shared headset mix."""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

from nemo.collections.asr.parts.utils.diarization_utils import get_num_of_spk_from_labels
from nemo.collections.asr.parts.utils.speaker_utils import rttm_to_labels

base = Path(__file__).resolve().parents[1]
root = (base / ".artifacts").resolve()
parser = argparse.ArgumentParser()
parser.add_argument("latency", choices=("30.4", "1.04", "0.64", "0.32"))
args = parser.parse_args()


@lru_cache(maxsize=None)
def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def rttm(uid, path):
    lines = [line.split() for line in path.read_bytes().splitlines() if line.strip()]
    assert all(r[0] == b"SPEAKER" and r[1] == uid.encode() for r in lines)
    return [row[2:] for row in lines]


records = {}
groups = defaultdict(list)
for channel, manifest in (("sc", "manifest.json"), ("mhm", "mhm.json")):
    name = f"nemo-nsf-{channel}-{args.latency}"
    folder = root / "outputs" / name
    frame_proof = read(base / "evidence/inputs" / (name + "-repeat-frames.json"))
    assert frame_proof["primary"] == name and frame_proof["recordings"] == 160
    assert frame_proof["different_elements"] == 0 and frame_proof["identical_rttms"] == 160
    frames = {r["uid"]:r for r in frame_proof["rows"]}
    records[channel] = {}
    for r in read(root / "data/nemotron-eval" / manifest):
        if r["condition"] != "nsf-" + channel:
            continue
        uid = r["session"]
        assert uid not in records[channel]
        file, ref, hyp = Path(r["file"]), Path(r["ref"]), folder / "rttm" / (uid + ".rttm")
        assert digest(file) == r["sha256"] and digest(ref) == r["reference_sha256"]
        assert digest(hyp) == frames[uid]["rttm_sha256"][0]
        record = dict(audio_sha256=digest(file), reference_sha256=digest(ref), hypothesis_sha256=digest(hyp),
                      input_frames=r["frames"], tensor_sha256=frames[uid]["primary_tensor_sha256"],
                      tensor_shape=frames[uid]["shape"], tensor_dtype=frames[uid]["dtype"],
                      reference_count=get_num_of_spk_from_labels(rttm_to_labels(str(ref))),
                      hypothesis_count=get_num_of_spk_from_labels(rttm_to_labels(str(hyp))))
        records[channel][uid] = record
        if channel == "mhm":
            groups[file.stem].append(uid)
    assert records[channel].keys() == frames.keys()
assert len(groups) == 80 and records["sc"].keys() == records["mhm"].keys()
rows = []
for meeting, pair in sorted(groups.items()):
    a, b = sorted(pair)
    row = dict(meeting=meeting, sessions=[a, b])
    for channel in ("sc", "mhm"):
        x, y = (records[channel][uid] for uid in (a, b))
        assert x["reference_count"] == y["reference_count"]
        folder = root / "outputs" / f"nemo-nsf-{channel}-{args.latency}" / "rttm"
        row[channel] = dict(recordings=[x,y], equal_audio=x["audio_sha256"] == y["audio_sha256"],
                            equal_posteriors=all(x[key] == y[key] for key in ("tensor_sha256","tensor_shape","tensor_dtype")),
                            equal_counts=x["hypothesis_count"] == y["hypothesis_count"],
                            equal_rttm_intervals=rttm(a,folder/(a+".rttm")) == rttm(b,folder/(b+".rttm")))
    assert all(records["sc"][uid]["reference_sha256"] == records["mhm"][uid]["reference_sha256"] for uid in (a,b))
    rows.append(row)
summary = {}
for channel in ("sc", "mhm"):
    counts = Counter(r["hypothesis_count"]-r["reference_count"] for r in records[channel].values())
    summary[channel] = dict(count_errors=dict(sorted(counts.items())), **{
        key:sum(row[channel][key] for row in rows)
        for key in ("equal_audio","equal_posteriors","equal_counts","equal_rttm_intervals")})
    assert abs(100*counts[0]/160 - read(root/"outputs"/f"nemo-nsf-{channel}-{args.latency}"/"score.json")["SCA_percent"]) < 1e-10
report = dict(latency_seconds=args.latency, meetings=len(rows), recordings_per_condition=160, summary=summary, rows=rows)
(base / "evidence/inputs" / f"nemo-nsf-paired-microphones-{args.latency}.json").write_text(json.dumps(report, indent=2) + "\n")
print(summary, flush=True)
