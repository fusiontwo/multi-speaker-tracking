"""Verify the cited receipts, frozen rounding rule, and independent repeats for sixteen claims."""

import argparse
import json
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from common.file_hash import sha256_file as digest

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "results/reproduction"
TRACK = EVIDENCE / "track_a"


def read(path):
    return json.loads(path.read_text())


def displayed(value, published):
    expected = Decimal(published)
    return Decimal(str(value)).quantize(expected, rounding=ROUND_HALF_UP) == expected


def full_paper_evidence(model, claim, scores_passed):
    """Validate the evidence bound to the reviewed paper target, including fresh-run identity."""
    if not scores_passed or claim.get("unresolved_paper_condition"):
        raise ValueError(f"Unresolved numerical or protocol requirement for {model}")
    gates = claim.get("paper_evidence_sha256", {})
    required = {"model_and_training", "complete_split_and_protocol", "representative_scores",
                "independent_inference_and_environment", "code_config_weights_logs"}
    if gates.keys() != required:
        raise ValueError(f"Missing full-paper evidence for {model}")
    for requirement, files in gates.items():
        if not files or any(digest(ROOT / path) != expected for path, expected in files.items()):
            raise ValueError(f"Missing or changed {requirement} evidence for {model}")
    return gates


def community_ihm_condition(protocol):
    directory = ROOT / "results/audit_16/confirm_20261125"
    path = directory / "community_ihm_verified.json"
    proof = read(path)
    score_paths = [directory/f"community_ihm_{k}.json" for k in ("cpu","gpu")]
    scores = [read(p) for p in score_paths]
    target = proof["published_DER_percent"]
    values = [100*s["DER"] for s in scores]
    if (proof["frozen_acceptance_sha256"] != digest(protocol)
            or proof["native_scores_sha256"] != [digest(p) for p in score_paths]
            or proof["nist_log_sha256"] != digest(path.with_suffix(".log.gz"))
            or len(proof["installation_paths"]) != 2 or len(set(proof["installation_paths"])) != 2
            or len(proof["meetings"]) != 16 or values != proof["native_DER_percent"]
            or len(proof["NIST_DER_percent"]) != 2 or target != "17.0"
            or any(not displayed(v, target) for v in values+proof["NIST_DER_percent"])):
        raise ValueError("Community-1 IHM original acoustic trial or native score changed")
    return dict(scope=proof["benchmark"], model_revision=proof["revision"], metric="DER %",
                published=target, measured=values, evidence_sha256=digest(path))


def community_sdm_condition(target, protocol):
    directory = ROOT / "results/audit_16/confirm_20261125/community_sdm_condition"
    proof = read(directory / "verified.json")
    receipts = ("native_first.json", "native_repeat.json", "waveform_and_segments.json")
    if (proof["input_receipts"] != {name: digest(directory / name) for name in receipts}
            or proof["registered_protocol_sha256"] != digest(protocol)):
        raise ValueError("Community-1 SDM score inputs or registered protocol changed")
    scores = [read(directory / name) for name in receipts[:2]]
    recordings = read(directory / receipts[2])
    values = [100 * score["DER"] for score in scores]
    if (proof["native_DER_percent"] != values or proof["published_DER_percent"] != target
            or values[0] != values[1] or not displayed(values[0], target)
            or proof["meetings"] != 16 or recordings["matching"] != 16
            or len(set(proof["installation_paths"])) != 2
            or not all(score["complete"] and len(score["sessions"]) == 16 for score in scores)):
        raise ValueError("Community-1 SDM condition or independent result changed")
    return dict(scope=proof["benchmark"], model_revision=proof["revision"], metric="DER %",
                published=target, measured=values, evidence_sha256=digest(directory / "verified.json"))


def paper_results(targets):
    comparisons = read(TRACK / "comparisons.json")
    v1 = read(TRACK / "diarizen_v1_score.json")
    v2 = read(TRACK / "diarizen_v2_score.json")
    turbo = read(TRACK / "dicow_turbo_score.json")
    community = read(TRACK / "clean_community1_score.json")
    native = read(TRACK / "community1_native_metrics.json")
    old_dover = read(TRACK / "dover_paper.json")

    def repeated(key):
        r = comparisons[key]
        return r["complete"] and r["exact"] == r["expected"] == r["observed"] == 16

    errors = sum(m["tcp_errors"] for m in turbo["meetings"].values())
    words = sum(m["words"] for m in turbo["meetings"].values())
    fusion = old_dover["outputs"]["rttm_dl_test"]
    clean = read(EVIDENCE / "clean_revision_tests.json")
    return {
        "pyannote_community1": {
            "conditions": community["complete"]
            and native["complete"]
            and repeated("community1")
            and repeated("clean_community1"),
            "checks": [
                (
                    community["dscore_DER_percent"],
                    targets["community1_ami_sdm_der_pct"],
                ),
                (100 * native["DER"], targets["community1_ami_sdm_der_pct"]),
            ],
        },
        "diarizen": {
            "conditions": v1["complete"]
            and v2["complete"]
            and repeated("diarizen_v1")
            and repeated("diarizen_v2"),
            "checks": [
                (100 * v1["summary"]["DER"], targets["diarizen_v1_dicow_ami_der_pct"]),
                (v1["summary"]["MSCE"], targets["diarizen_v1_count_mae"]),
                (v2["dscore_DER_percent"], targets["diarizen_v2_ami_der_pct"]),
            ],
        },
        "dicow": {
            "conditions": turbo["complete"]
            and repeated("dicow_turbo")
            and words == 89875
            and errors == 16697,
            "checks": [(100 * errors / words, targets["dicow_turbo_ami_tcpwer_pct"])],
        },
        "dover_lap": {
            "conditions": old_dover["all_sessions"] == 16
            and all(
                digest(TRACK / filename) == fusion
                for filename in ("dover_paper.rttm", "dover_paper_repeat.rttm")
            )
            and clean["paper_era_dover"]["author_rttm_sha256"] == fusion
            and clean["paper_era_dover"]["repeat_sha256"] == [fusion, fusion],
            "checks": [
                (old_dover["md_eval_pct"], str(old_dover["original_DER_pct"])),
                (
                    old_dover["independent_dscore_pct"],
                    str(old_dover["original_DER_pct"]),
                ),
            ],
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    claims = read(ROOT / "docs/reproduction/claims.json")
    protocol_file = ROOT / "docs/reproduction/protocol.json"
    contract = read(protocol_file)
    if set(claims) != set(read(ROOT / "configs/uma16_tasks.json")) or len(claims) != 16:
        raise ValueError("Expected every registered baseline exactly once")
    paper = paper_results(contract["fixed_examples"])
    rows = {}
    for model, claim in claims.items():
        if claim["grade"] not in contract["statuses"]:
            raise ValueError(f"Unregistered grade for {model}")
        evidence = {name: digest(ROOT / name) for name in claim["evidence"]}
        # The numeric comparisons below describe single published conditions.
        # Keep the full-system adjudication and its outstanding dependency visible.
        gap = claim.get("unresolved_paper_condition")
        if claim["grade"] == "PAPER_REPRODUCED" and gap:
            raise ValueError(f"Unresolved paper condition for {model}: {gap}")
        if claim["grade"] != "PAPER_REPRODUCED" and not gap:
            raise ValueError(f"Missing reason for the incomplete paper result for {model}")
        row = dict(grade=claim["grade"], paper_comparison_eligible=False, scope=claim["scope"], unresolved_paper_condition=gap,
                   evidence_sha256=evidence)
        passes = False
        if model in paper:
            r = paper[model]
            row["independent_protocol_checks_pass"] = bool(r["conditions"])
            row["numeric_checks"] = [
                dict(measured=v, published=t, passed=displayed(v, t))
                for v, t in r["checks"]
            ]
            passes = r["conditions"] and all(c["passed"] for c in row["numeric_checks"])
            row["published_condition_checks_pass"] = passes
            if "verified_stage" in claim:
                row["verified_stage"] = dict(scope=claim["verified_stage"], numeric_and_repeat_checks_pass=passes)
        if claim["grade"] == "PAPER_REPRODUCED":
            # A validator for a published component cannot certify the parent
            # claim. Full protocol coverage must also be checked by its validator.
            verified = passes and paper[model].get("complete_paper_protocol_verified", False)
            row["paper_evidence_sha256"] = full_paper_evidence(model, claim, verified)
            row["paper_comparison_eligible"] = True
        if model == "pyannote_community1":
            row["verified_comparison_conditions"] = [
                community_sdm_condition(contract["fixed_examples"]["community1_ami_sdm_der_pct"], protocol_file),
                community_ihm_condition(protocol_file),
            ]
        rows[model] = row
    result = dict(
        protocol_sha256=digest(protocol_file),
        primary_Track_A_counts=dict(Counter(r["grade"] for r in rows.values())),
        eligible_paper_baselines=[name for name,row in rows.items() if row["paper_comparison_eligible"]],
        Track_A=rows,
        Track_B={name: "BLOCKED" for name in rows},
        Track_B_reason="No co-present 8–10 speaker UMA-16 original with recording-clock reference; confirmed by researcher",
    )
    a.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
