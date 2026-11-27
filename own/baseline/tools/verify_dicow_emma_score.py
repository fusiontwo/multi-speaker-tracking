"""Apply the public EMMA server's evaluator locally to its own AMI reference and raw-run decoder hypotheses."""
import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile

import meeteval

from dicow_runs import base, cuts, reference_path, root, scored_recordings
from fetch_reference_assets import acquire

parser = argparse.ArgumentParser()
parser.add_argument("channel", choices=("ihm", "sdm"))
parser.add_argument("turns", choices=("oracle", "diar", "diar-direct"))
parser.add_argument("--session")
parser.add_argument("--repeat", action="store_true")
parser.add_argument("--native", action="store_true")
parser.add_argument("--publication-version-control", action="store_true",
                    help="Score with the 0.4.3 release available when the paper was submitted.")
args = parser.parse_args()
expected_version = "0.4.3" if args.publication_version_control else "0.4.2"
assert version("meeteval") == expected_version
if args.publication_version_control:
    assert Path(meeteval.__file__).resolve().is_relative_to(root/'env/emma-meeteval-043')
acquire("emma-scorer")
source = root / "docs/emma-scorer"
sys.path.insert(0, str(source))
from leaderboard_server import LeaderboardServer

dataset = "ami-ihm-mix" if args.channel == "ihm" else "ami-sdm"
release = json.loads((base / "locks/dicow-emma-reference.json").read_bytes())
task = "single_channel_gt_diar" if args.turns == "oracle" else "single_channel_real_diar"
expected_path = f"references/{task}/{dataset}.json"
entries = {r["path"]: r["sha256"] for r in release["files"]}
if expected_path in entries:
    reference = root / "docs/emma" / (dataset + ".json")
else:
    scorer_release = json.loads((base / "locks/dicow-emma-scorer.json").read_bytes())
    assert scorer_release["commit"] == release["commit"]
    entries.update({r["path"]: r["sha256"] for r in scorer_release["files"]})
    reference = source / expected_path
reference_hash = hashlib.sha256(reference.read_bytes()).hexdigest()
assert reference_hash == entries[expected_path]
run = (f"dicow-independent-ami-{args.channel}-{args.turns}" if args.repeat
       else f"dicow-ami-{args.channel}-{args.turns}-ctc")
if args.native:
    run += '-native'
folder = root / "outputs" / run
if not args.session:
    assert json.loads((folder / "score.json").read_bytes())["recordings"] == 16
refs = meeteval.io.load(reference).groupby("session_id")
cutset = reference_path(f"ami/{dataset}_cutset_test")
names = {}
selected = set()
for cut in cuts(cutset):
    native_id = cut["recording"]["id"]
    original_id, = {s["recording_id"] for s in cut["supervisions"]}
    public_id = native_id if native_id in refs else original_id
    names[native_id] = public_id
    if args.session is None or args.session == original_id:
        selected.add(public_id)
assert set(names.values()) == set(refs) and len(names) == len(refs) == 16
assert len(selected) == (1 if args.session else 16)
seen = {}
hypotheses = []
native = dict(errors=0, length=0, insertions=0, deletions=0, substitutions=0)
for _,report,_,row in scored_recordings(folder):
    uid = row["session_id"]
    public_id = names[uid]
    if public_id not in selected:
        continue
    assert public_id not in seen
    hyp = report.parent / "wer" / uid / "tcp_wer_hyp.json"
    for seg in meeteval.io.load(hyp):
        assert seg["session_id"] == uid
        hypotheses.append(dict(seg, session_id=public_id))
    seen[public_id] = hashlib.sha256(hyp.read_bytes()).hexdigest()
    for k in native:
        native[k] += int(row["tcp_" + k])
assert set(seen) == selected
ref = meeteval.io.SegLST([s for uid in sorted(seen) for s in refs[uid]])
hyp = meeteval.io.SegLST(hypotheses)
with tempfile.TemporaryDirectory() as work:
    server = LeaderboardServer(reference_base_path=reference.parent, tasks_metadata_path=source / "tasks_metadata.json",
                               local_leaderboard_path=work)
    results = server._evaluate_dataset(hyp, ref, normalize=True)
observed = {k: int(results["tcp_" + k]) for k in native}
report = dict(run=run, recordings=len(seen), paper_task=task, official_reference_sha256=reference_hash,
              emma_commit=release["commit"], hypothesis_sha256=seen, session_ids={k:v for k,v in names.items() if v in seen},
              cutset_sha256=hashlib.sha256(cutset.read_bytes()).hexdigest(), native=native, emma=observed,
              count_differences={k:observed[k]-native[k] for k in native},
              emma_tcpwer_percent=float(results["tcp_wer"])*100, native_tcpwer_percent=100*native["errors"]/native["length"])
suffix = "-emma-score.json"
if args.publication_version_control:
    build = base / "evidence/inputs/meeteval-043-build.json"
    report.update(meeteval_version=version("meeteval"), build_sha256=hashlib.sha256(build.read_bytes()).hexdigest(),
                  canonical_meeteval_version="0.4.2", purpose="Score sensitivity to the unpinned EMMA package")
    suffix = "-emma-meeteval-043.json"
out = base / "evidence/inputs" / (run + "-" + (args.session or "all") + suffix)
out.write_text(json.dumps(report, indent=2) + "\n")
print(out.name, report["recordings"], report["native_tcpwer_percent"], report["emma_tcpwer_percent"], report["count_differences"])
