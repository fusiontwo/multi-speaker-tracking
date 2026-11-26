"""Compare published SGLang CI aggregates with the fresh MOSS raw-audio runs."""
import ast
import hashlib
import json
from math import isclose
from pathlib import Path
import sys
from urllib.request import urlopen

from fetch_reference_assets import BASE, ROOT, fetch
from moss_runs import read_run, targets


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assigned_literal(path, variable):
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == variable for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing {variable} in {path}")


def action(resource):
    path = cache / ("actions-" + resource.replace("/", "-") + ".json")
    if not path.exists():
        with urlopen(f"https://api.github.com/repos/{lock['code_repo']}/actions/{resource}", timeout=45) as reply:
            data = reply.read()
        json.loads(data)
        path.write_bytes(data)
    return read(path)


lock = read(BASE / "locks/moss-serving-comparison.json")
cache = ROOT / "docs/sglang-moss-ci"
for name, sha in lock["code"].items():
    url = f"https://raw.githubusercontent.com/{lock['code_repo']}/{lock['code_revision']}/{name}"
    fetch(cache / name, url, sha)
for name, sha in lock["reports"].items():
    url = f"https://huggingface.co/datasets/{lock['report_repo']}/resolve/{lock['report_revision']}/{name}"
    fetch(cache / Path(name).name, url, sha)

summary = read(cache / "manual-ci-multispeaker-summary.json")
run = action(f"runs/{summary['run_id']}")
job = action(f"jobs/{summary['job_id']}")
assert job["run_id"] == run["id"] == summary["run_id"] and job["id"] == summary["job_id"]
assert job["head_sha"] == run["head_sha"] == summary["tested_head"] == lock["code_revision"]
assert job["conclusion"] == "success" and summary["status"] == "passed"
assert summary["evaluated_requests"] == 1646 and summary["failed_requests"] == 0

same_scorer = {}
for name, sha in read(BASE / "locks/moss-scorer.json")["files"].items():
    if name.startswith("benchmarks/metrics/"):
        assert lock["code"][name] == sha == digest(ROOT / "src/sglang-eval" / name)
        same_scorer[name] = sha
assert len(same_scorer) == 2
prompts = read(BASE / "locks/moss-paper-prompts.json")["prompts"]
builder = cache / "sglang_omni/models/moss_transcribe_diarize/request_builders.py"
default_prompt = assigned_literal(builder, "DEFAULT_TRANSCRIBE_DIARIZE_PROMPT")
assert default_prompt == prompts["timestamps"] and default_prompt != prompts["movies"]
test = cache / "tests/test_model/test_asr_ci_multi_speaker.py"
long_limit = assigned_literal(test, "MOSS_TD_LONG_MAX_NEW_TOKENS")
assert long_limit == 65536

output = ROOT / "outputs"
duration = read(BASE / "evidence/inputs/moss-duration-basis.json")
model = read(BASE / "locks/hub.json")["moss"]
metric_names = ("cer_no_spk", "cp_cer", "delta_cer")
comparison = {}
for corpus, folder, remote, expected in [
    ("google", "moss-google", "moss_transcribe_diarize_googletime_results.json", 25),
    ("movies", "moss-movies-paper", "moss_transcribe_diarize_results.json", 800),
]:
    verified = read_run(output / folder, corpus, "moss")
    assert verified
    path = output / folder / "score.json"
    local = read(path)
    ci = read(cache / remote)
    release = read(BASE / f"locks/moss-{corpus}.json")
    assert ci["provenance"]["per_sample_removed"]
    for key in ("run_id", "job_id", "artifact_id", "tested_head"):
        assert ci["provenance"][key] == summary[key]
    assert ci["config"]["split"] == "validation" and ci["config"]["repo_id"] == release["id"]
    assert ci["config"]["model_path"] == model["id"]
    assert ci["summary"]["evaluated"] == ci["speed"]["completed_requests"] == expected
    assert ci["speed"]["failed_requests"] == 0
    actual_mean = duration[corpus]["all_physical"]["mean"]
    assert round(actual_mean, 3) == ci["speed"]["audio_duration_mean_s"]
    own, theirs = local["metrics"], ci["diarization_metrics"]
    assert own["cer_valid_samples"] == theirs["cer_valid_samples"]
    assert own["cp_cer_valid_samples"] == theirs["cp_cer_valid_samples"]
    measurements = {}
    for key, target, appendix in zip(metric_names, targets[corpus], verified["values"], strict=True):
        measurements[key] = dict(paper_percent=target, raw_run_appendix_percent=appendix,
                                 raw_run_common_scorer_percent=100 * own[key], ci_percent=100 * theirs[key],
                                 raw_minus_ci_common_scorer_pp=100 * (own[key] - theirs[key]),
                                 raw_appendix_minus_paper_pp=appendix-target)
    generation_limits = {r["generation"]["max_new_tokens"] for r in local["inputs"]}
    assert generation_limits == ({long_limit} if corpus == "google" else {5120})
    comparison[corpus] = dict(
        samples=expected, valid_text_samples=own["cer_valid_samples"], repository=release["id"],
        local_dataset_revision=release["sha"], local_score_sha256=digest(path),
        publication=remote, source_report_before_redaction_sha256=ci["provenance"]["original_json_sha256"],
        mean_audio_seconds_raw=actual_mean, mean_audio_seconds_ci=ci["speed"]["audio_duration_mean_s"],
        ci_finish_reasons_observed=ci["speed"]["finish_reason_observed"],
        raw_instruction="timestamps" if corpus == "google" else "movies",
        ci_default_instruction="timestamps", raw_requested_max_new_tokens=generation_limits.pop(),
        ci_requested_max_new_tokens=long_limit if corpus == "google" else None,
        measurements=measurements,
    )
    if corpus == "google":
        key = "speaker_timestamp_der_"
        components = {}
        for label, source in [("raw", own), ("ci", theirs)]:
            assert source[key + "valid_samples"] == expected and source[key + "collar"] == 0
            numbers = {k: source[key + k] for k in ("false_alarm", "missed_detection", "confusion", "total_seconds")}
            result = sum(numbers[k] for k in ("false_alarm", "missed_detection", "confusion")) / numbers["total_seconds"]
            assert isclose(result, source["speaker_timestamp_der"], rel_tol=1e-12)
            components[label] = dict(**numbers, der_percent=100 * result)
        assert components["raw"]["total_seconds"] == components["ci"]["total_seconds"]
        comparison[corpus]["timestamp_scoring"] = components

report = dict(
    diagnostic="External scalar comparison; local raw-audio replication counts are unchanged.",
    job=job["html_url"], workflow=run["html_url"], workflow_conclusion=run["conclusion"],
    job_name=job["name"], job_conclusion=job["conclusion"], tested_head=job["head_sha"],
    report_revision=lock["report_revision"], original_private_archive_sha256=summary["artifact_sha256"],
    local_checkpoint_revision=model["revision"], identical_scorer_files=same_scorer,
    default_prompt_sha256=hashlib.sha256(default_prompt.encode()).hexdigest(),
    ci_default_temperature=assigned_literal(builder, "DEFAULT_TEMPERATURE"),
    ci_unset_short_request_floor_tokens=assigned_literal(builder, "_MIN_SCALED_OUTPUT_TOKENS"),
    ci_unset_short_request_tokens_per_second=assigned_literal(builder, "_OUTPUT_TOKENS_PER_AUDIO_SECOND"),
    limits=["The CI export omits per-recording predictions, audio hashes and resolved Hub revisions.",
            "The paper's recording-level outputs are unavailable for this comparison."],
    cohorts=comparison,
)

# The 41 existing default-instruction records predate per-file runtime capture.
# Only the original receipt, matching source audio and the outputs support this comparison.
sys.path.insert(0, str(ROOT / "src/sglang-eval"))
from benchmarks.metrics.transcribe_diarize_metrics import DiarizationRow, compute_diarization_metrics

stock_dir = output / "moss-movies"
paper_dir = output / "moss-movies-paper"
retained = read(stock_dir / "interrupted.json")["files"]
pilot = read(BASE / "evidence/inputs/moss-paper-prompt-pilot.json")
assert len(retained) == pilot["stock_predictions_preserved"] == 41
assert retained["val_000001.json"] == pilot["stock_timestamps_result_sha256"]
data = ROOT / "data/moss-movies/validation"
refs = {r["file_name"]: r["transcription"] for r in map(json.loads, (data / "metadata.jsonl").read_text().splitlines())}
inputs = {r["sample"]: r for r in read(paper_dir / "score.json")["inputs"]}
paired = {"default": [], "paper": []}
for filename, stock_sha in sorted(retained.items()):
    stock_file, paper_file = stock_dir / filename, paper_dir / filename
    assert digest(stock_file) == stock_sha
    stock, paper = read(stock_file), read(paper_file)
    uid = stock["file_name"]
    assert uid == paper["file_name"] and Path(uid).stem == Path(filename).stem
    assert digest(paper_file) == inputs[uid]["prediction_sha256"]
    assert stock["input_sha256"] == paper["input_sha256"] == inputs[uid]["audio_sha256"] == digest(data / uid)
    for name, item in [("default", stock), ("paper", paper)]:
        paired[name].append(DiarizationRow(uid, str(data / uid), refs[uid], item["raw_text"]))
summary_keys = (*metric_names, "cer_valid_samples", "cp_cer_valid_samples", "speaker_timestamp_der_valid_samples")
paired_metrics = {}
for name, rows in paired.items():
    values = compute_diarization_metrics(rows).metrics_percent
    paired_metrics[name] = {key: values[key] for key in summary_keys}
report["paired_movies_diagnostic"] = dict(
    samples=len(retained), retained_receipt_sha256=digest(stock_dir / "interrupted.json"),
    retained_files_have_runtime_receipts=all("runtime" in read(stock_dir / f) for f in retained),
    local_percent_and_counts=paired_metrics,
)
dest = BASE / "evidence/inputs/moss-serving-comparison.json"
dest.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
for corpus, details in comparison.items():
    print(corpus, {key: round(row["raw_minus_ci_common_scorer_pp"], 5)
                   for key, row in details["measurements"].items()})
print("paired Movies", paired_metrics)
