"""Account for the published-code DER difference on the original 490-recording roster."""
import hashlib
import json
import math
from pathlib import Path

here = Path(__file__).resolve().parent
root = here.parents[1]
outputs = root / ".artifacts/outputs"
release = outputs / "community-benchmark-msdwild/native-details"
august = outputs / "community-published-msdwild-20261203/august"
error_fields = ("false alarm", "missed detection", "confusion")


def load(path):
    return json.loads(path.read_bytes())


def error(components):
    return math.fsum(components[k] for k in error_fields)


def main():
    completed = load(here / "community-cross/complete.json")
    partitions = load(here / "community-partitions.json")["rows"]
    assert set(completed["receipts"]) == {uid for uid, row in partitions.items() if row["partition"] == "changed"}
    assert len(partitions) == 490 and len(completed["receipts"]) == 259
    totals = {key: [] for key in ("ref", "release", "august", "assignment", "device", "residual")}
    differences = {key: [] for key in ("device", "residual", "partitions")}
    for uid in sorted(partitions):
        original = load(release / f"{uid}.json")["components"]
        earlier = load(august / f"{uid}.json")["components"]
        totals["ref"].append(original["total"])
        totals["release"].append(error(original))
        totals["august"].append(error(earlier))
        assert abs(original["total"] - earlier["total"]) < 1e-7
        if uid not in completed["receipts"]:
            assert partitions[uid]["partition"] == "global_relabel_only"
            assert all(abs(original[k] - earlier[k]) < 1e-7 for k in error_fields)
            continue
        entry = completed["receipts"][uid]
        raw = (root / entry["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
        row = json.loads(raw)
        assert row["uid"] == uid
        for key in (*error_fields, "total"):
            assert abs(row["release_gpu"][key] - original[key]) < 1e-7
            assert abs(row["august_cpu"][key] - earlier[key]) < 1e-7
        cpu = row["release_cpu"]
        crossed = row["release_cpu_plus_august_assignment"]
        totals["assignment"].append(error(cpu) - error(crossed))
        totals["device"].append(error(original) - error(cpu))
        totals["residual"].append(error(crossed) - error(earlier))
        if any(abs(original[k] - cpu[k]) > 1e-7 for k in error_fields):
            differences["device"].append(uid)
        if any(abs(crossed[k] - earlier[k]) > 1e-7 for k in error_fields):
            differences["residual"].append(uid)
        if not row["august_turns_equal_after_global_relabel"]:
            differences["partitions"].append(uid)
    totals = {key: math.fsum(values) for key, values in totals.items()}
    assert abs(totals["release"] - totals["august"] - sum(totals[k] for k in ("assignment", "device", "residual"))) < 1e-7
    result = dict(recordings=len(partitions), unchanged_partitions=231, crossed=len(completed["receipts"]),
                  differences=differences, seconds=totals,
                  percentage_points={key: 100 * seconds / totals["ref"] for key, seconds in totals.items() if key != "ref"},
                  paper_pipeline_revision=None)
    out = here / "community-cross-score.json"
    tmp = out.with_suffix(".pending")
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(out)


if __name__ == "__main__":
    main()
