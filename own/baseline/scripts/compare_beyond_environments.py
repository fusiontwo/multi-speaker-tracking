"""Verify full recordings, thresholds, intervals and NIST scores across two PyTorch installations."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from common.file_hash import sha256_file
from scripts.compare_beyond_pretraining import load


def segments(row):
    return Counter((item["speaker"], item["start"], item["end"]) for item in row["segments"])


def ramc_inputs(directories, scores, transport):
    original = json.loads(transport.read_text())
    expected = original["test_originals"]
    if not original["full_test"] or len(expected) != 43:
        raise ValueError("Missing original RAMC test metadata")
    orders = []
    for directory, score in zip(directories, scores, strict=True):
        path = directory/"inputs.jsonl"
        if sha256_file(path) != score["inputs_sha256"] or score["manifest_sha256"] != original["manifest_sha256"]:
            raise ValueError("Changed RAMC input or reference manifest")
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        orders.append([r["session"] for r in rows])
        for r in rows:
            audio = expected[r["session"]]
            recording = dict(recording="original", channels=1, audio_paths=[audio["path"]], duration=audio["seconds"])
            if (r != dict(dataset="magicdata-ramc", session=r["session"], split="test", recordings=[recording])
                    or sha256_file(Path(audio["path"])) != audio["sha256"]):
                raise ValueError(f"Unmatched or annotated inference input: {r['session']}")
    if orders != [sorted(expected), sorted(expected, reverse=True)]:
        raise ValueError("Require both full RAMC orders")
    return set(expected)


def notsofar_orders(directories, scores, protocol, logs):
    receipt = json.loads(protocol.read_text())
    roster = receipt["recordings"]
    if len(roster) != 129:
        raise ValueError("Incomplete NOTSOFAR test roster")
    for directory, score in zip(directories, scores, strict=True):
        path = directory/"inputs.jsonl"
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if (sha256_file(path) != score["inputs_sha256"] or score["manifest_sha256"] != receipt["manifest_sha256"]
                or len(rows) != 129 or {r["session"] for r in rows} != set(roster)):
            raise ValueError("Different NOTSOFAR source population")
        for row in rows:
            if (set(row) != {"dataset","session","split","recordings"} or row["dataset"] != "notsofar"
                    or row["split"] != "test" or len(row["recordings"]) != 1
                    or [sha256_file(p) for p in row["recordings"][0]["audio_paths"]] != roster[row["session"]]):
                raise ValueError(f"Different test waveform or annotated input: {row['session']}")
    orders = []
    for log in logs:
        records = [json.loads(line) for line in log.read_text().splitlines() if line.startswith("{")]
        order = [r["session"] for r in records if r.get("dataset") == "notsofar" and "estimated_count" in r]
        orders.append(order)
    if orders != [sorted(roster), sorted(roster,reverse=True)]:
        raise ValueError("Original inference logs must contain all 129 opposite-order executions")
    return receipt["checkpoint_sha256"], set(roster), orders


def alimeeting_orders(directories, scores, protocol, logs):
    release = json.loads(protocol.read_text())
    roster = release["recordings"]
    if (release["split"] != "test" or release["sessions"] != 20 or len(roster) != 20
            or roster.keys() != release["annotations"].keys()):
        raise ValueError("Incomplete original AliMeeting far test roster")
    registrations = [json.loads((d/"recordings/inputs.json").read_text()) for d in directories]
    first, second = registrations
    if (first["torch"] == second["torch"] or Path(first["python"]).parent == Path(second["python"]).parent
            or any(first[key] != second[key] for key in ("code", "device", "checkpoint", "manifest"))
            or first["device"] != "cpu" or not first["code"]):
        raise ValueError("Require two separately installed PyTorch versions with identical source and weights")
    for sid, audio in roster.items():
        reference = release["annotations"][sid]
        if (not audio["matched_publisher_hf"] or sha256_file(audio["path"]) != audio["mono_sha256"]
                or sha256_file(reference["path"]) != reference["grid_sha256"]
                or sha256_file(reference["rttm"]) != reference["rttm_sha256"]):
            raise ValueError(f"Changed original AliMeeting test waveform or annotation for {sid}")
    orders = []
    for index, (directory, score, registration, log) in enumerate(zip(directories, scores, registrations, logs, strict=True)):
        inputs = directory/"inputs.jsonl"
        if (sha256_file(inputs) != registration["inputs"] or registration["inputs"] != score["inputs_sha256"]
                or score["manifest_sha256"] != registration["manifest"] or registration["manifest"] != release["manifest_sha256"]
                or score["checkpoint_sha256"] != registration["checkpoint"] or not registration["memory_efficient_attention"]):
            raise ValueError("AliMeeting recording registration differs from scoring inputs")
        expected = sorted(roster, reverse=bool(index))
        rows = [json.loads(line) for line in inputs.read_text().splitlines()]
        if [r["session"] for r in rows] != expected:
            raise ValueError("Require full opposite-order AliMeeting inputs")
        for row in rows:
            sid = row["session"]
            audio = roster[sid]
            waveform = dict(recording="mono", channels=1, audio_paths=[audio["path"]], duration=audio["frames"]/16000)
            if row != dict(dataset="alimeeting-far", session=sid, split="test", recordings=[waveform]):
                raise ValueError(f"Changed or annotated AliMeeting acoustic input for {sid}")
        emitted = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{"')]
        order = [r["session"] for r in emitted if r.get("dataset") == "alimeeting-far" and "estimated_count" in r]
        if order != expected:
            raise ValueError("Incomplete or repeated AliMeeting acoustic execution order")
        orders.append(order)
    return first["checkpoint"], set(roster), orders, registrations


def compare(first, second, ramc_transport=None, notsofar_logs=None, alimeeting_test=None):
    directories = (first, second)
    scores, runs = zip(*(load(directory) for directory in directories), strict=True)
    orders = None
    registrations = None
    logs = notsofar_logs
    if alimeeting_test is not None:
        protocol, *logs = alimeeting_test
        checkpoint, roster, orders, registrations = alimeeting_orders(directories, scores, protocol, logs)
    elif notsofar_logs is not None:
        protocol = second/"protocol.json"
        checkpoint, roster, orders = notsofar_orders(directories,scores,protocol,notsofar_logs)
    elif ramc_transport is None:
        protocol = first/"protocol.json"
        receipt = json.loads(protocol.read_text())
        if receipt != json.loads((second/"protocol.json").read_text()) or len(receipt["recordings"]) != 129:
            raise ValueError("Different source code, model weights, audio bytes, seed, order or roster")
        checkpoint = receipt["checkpoint_sha256"]
        roster = set(receipt["recordings"])
    else:
        protocol = ramc_transport
        roster = ramc_inputs(directories, scores, protocol)
        checkpoint = scores[0]["checkpoint_sha256"]
    nist = []
    for directory, score, rows in zip(directories, scores, runs, strict=True):
        verified = json.loads((directory / "nist_native.json").read_text())
        if (set(rows) != roster or set(verified["sessions"]) != roster
                or score["checkpoint_sha256"] != checkpoint
                or verified["source_sha256"] != score["predictions_sha256"]
                or verified["log_sha256"] != sha256_file(directory / "nist_native.log.gz")
                or not verified["all_match_printed_precision"]):
            raise ValueError("Incomplete verification of scores, inputs or weights")
        nist.append(verified)
    if nist[0]["scorer_sha256"] != nist[1]["scorer_sha256"]:
        raise ValueError("Different native scorers")
    meetings = {}
    for sid in sorted(roster):
        a, b = (rows[sid] for rows in runs)
        for key in ("recording", "seed", "recording_seed", "seed_policy", "checkpoint_sha256",
                    "model_config", "feature_config", "decision_thresholds", "attention_backend"):
            if a[key] != b[key]:
                raise ValueError(f"Inference setting differs for {sid} ({key})")
        probabilities = [r["existence_probabilities"] for r in (a, b)]
        for row, vector in zip((a, b), probabilities, strict=True):
            if (row["decision_thresholds"] != {"activity": 0.5, "existence": 0.5}
                    or len(vector) != 9 or not all(math.isfinite(x) and 0 <= x <= 1 for x in vector)
                    or row["estimated_count"] != next((i for i, x in enumerate(vector) if x <= 0.5), len(vector))):
                raise ValueError(f"Invalid first-stop result for {sid}")
        left, right = segments(a), segments(b)
        terms = ("miss_seconds", "false_alarm_seconds", "confusion_seconds", "reference_speaker_seconds")
        meetings[sid] = dict(
            estimated_counts=[a["estimated_count"], b["estimated_count"]],
            slot_probability_max_abs=max(abs(x-y) for x,y in zip(*probabilities, strict=True)),
            intervals=[left.total(), right.total()],
            intervals_only_in_first=(left-right).total(), intervals_only_in_second=(right-left).total(),
            nist_max_abs_seconds=max(abs(nist[0]["sessions"][sid][k]-nist[1]["sessions"][sid][k]) for k in terms),
        )
    result = dict(recordings=len(meetings), inputs_protocol_sha256=sha256_file(protocol),
                checkpoint_sha256=checkpoint,
                predictions_sha256=[s["predictions_sha256"] for s in scores],
                DER_percent=[100*s["DER"] for s in scores],
                counts_changed=sum(len(set(r["estimated_counts"]))>1 for r in meetings.values()),
                meetings_with_interval_changes=[sid for sid,r in meetings.items()
                    if r["intervals_only_in_first"] or r["intervals_only_in_second"]],
                maximum_slot_probability_difference=max(r["slot_probability_max_abs"] for r in meetings.values()),
                maximum_nist_component_difference_seconds=max(r["nist_max_abs_seconds"] for r in meetings.values()),
                meetings=meetings)
    if orders is not None:
        result.update(execution_orders=orders, inference_log_sha256=[sha256_file(p) for p in logs])
    if registrations is not None:
        result.update(registrations=registrations, registrations_sha256=[
            sha256_file(directory/"recordings/inputs.json") for directory in directories])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("first", "second", "output"):
        parser.add_argument(name, type=Path)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--ramc-transport", type=Path, help="Verify the RAMC test WAV hashes and opposite recording orders")
    source.add_argument("--notsofar-order-logs",type=Path,nargs=2,metavar=("FORWARD","REVERSE"),
                        help="Verify monolithic and batched NOTSOFAR inference against their acoustic execution logs")
    source.add_argument("--alimeeting-test", type=Path, nargs=3, metavar=("RELEASE", "FORWARD_LOG", "REVERSE_LOG"),
                        help="Verify both installations, native annotations, original waveforms and opposite test orders")
    args = parser.parse_args()
    result = compare(args.first, args.second, args.ramc_transport, args.notsofar_order_logs, args.alimeeting_test)
    with args.output.open("x") as file:
        json.dump(result, file, indent=2)
        file.write("\n")
    print(json.dumps({k:v for k,v in result.items() if k not in ("meetings","execution_orders")}))
