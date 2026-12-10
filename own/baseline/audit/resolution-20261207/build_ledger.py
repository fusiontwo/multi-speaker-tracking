"""Publish one condition per row, retaining metric precision and provenance."""
import csv
import hashlib
import io
import json
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parents[2]
CONDITIONS = ROOT / "audit/completion-20261203/conditions.csv"
METRICS = ROOT / "research_baseline/paper_faithful/CONDITION_EVIDENCE_20261203.csv"
BINDINGS = ROOT / "audit/completion-20261203/acceptance/pass-bindings.json"


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    source = rows(CONDITIONS)
    bound = json.loads(BINDINGS.read_text())["conditions"]
    metrics = defaultdict(list)
    for row in rows(METRICS):
        metrics[row["condition_id"]].append(row)
    assert len(source) == len(metrics) == 126
    assert set(metrics) == {r["condition_id"] for r in source}
    assert set(bound) == {r["condition_id"] for r in source if r["frozen_status"] == "PASS"}

    result = []
    for condition in source:
        cid = condition["condition_id"]
        items = metrics[cid]
        names = [item["metric"] for item in items]
        assert len(set(names)) == len(names)

        def values(*fields):
            return json.dumps({r["metric"]: (r[fields[0]] if len(fields) == 1 else
                              {key: r[key] for key in fields}) for r in items}, ensure_ascii=False)

        def distinct(field):
            return json.dumps(list(dict.fromkeys(r[field] for r in items if r[field])), ensure_ascii=False)

        rescores = {}
        if cid in bound:
            for side in ("A", "B"):
                path = BINDINGS.parents[2] / "resolution-20261207" / "rescored" / f"{cid}-{side}.json"
                report = json.loads(path.read_text())
                assert report["passed"] and report["condition_id"] == cid
                rescores[side] = dict(path=str(path.relative_to(ROOT)), score=report["rescored"])

        final_values = values("strict_A","strict_B")
        errors = values("absolute_difference_A","absolute_difference_B")
        measurement = "frozen registered measurements"
        measured_evidence = []
        next_action = condition["next_command_or_external_dependency"]
        final_status = condition["frozen_status"]
        tracks = {row["component_track"] for row in items}
        released_spatex = tracks == {"released evaluation scenes / variable array"}
        released_phase = tracks == {"PAPER_FAITHFUL_RAW"} and condition["model"] == "phasecoder"
        if released_spatex or released_phase:
            assert final_status == "BLOCKED_ASSET"
            assert all(row["component_A"] and row["component_B"] for row in items)
            final_values = values("component_A", "component_B")
            errors = values("component_abs_difference_A", "component_abs_difference_B")
            measured_evidence = list(dict.fromkeys(
                path for row in items for path in row["component_evidence"].split("; ") if path))
            final_status = "PROTOCOL_UNVERIFIED"
            measurement = ("released 85.pt; original author evaluation scenes; native A/B; "
                           "unverified paper batching and post-hoc metric judgments"
                           if released_spatex else
                           "released 6M RAW; speech frames with a direction, averaged per recording; "
                           "paper recording list, validity mask and aggregation unverified")
        if released_spatex:
            measured_evidence.extend(["audit/resolution-20261207/spatex-inverse-scores.json",
                                      "audit/resolution-20261207/spatex-author-lags.json",
                                      "audit/resolution-20261207/spatex-author-amp.json",
                                      "audit/resolution-20261207/spatex-amp-cross/complete.json"])
            next_action = ("Confirm the authors' batch, precision and scoring conventions for the published row. "
                           "Use REPRODUCE.md for the registered native and separate endpoint-projected inverse runs.")
        if condition["model"]=="lseend" and condition["dataset"].startswith("AMI"):
            report_file = ROOT/"audit/resolution-20261207/lseend-oracle.json"
            reports = json.loads(report_file.read_bytes())
            split = "dev" if condition["dataset"].endswith("dev") else "test"
            mode = "oracle_sad" if "oracle SAD" in condition["condition"] else "raw"
            actual, delta = {}, {}
            for side in ("A", "B"):
                counts = reports[f"{side}-{split}"]["totals"][mode]["all"]
                numerator = sum(counts[k] for k in ("missed detection","false alarm","confusion"))
                rate = Decimal(100)*Decimal(numerator)/Decimal(counts["total"])
                path = ROOT/f".artifacts/outputs/lseend-paperfaithful-20261202/{side}/run-{split}-S5/score.json"
                native = json.loads(path.read_bytes(),parse_float=Decimal)
                assert not native["pilot"] and native["max_speakers"]==5 and native["recordings"]==(18 if split=="dev" else 16)
                assert abs(rate-native[mode]["DER_percent"])<Decimal("1e-12")
                actual[side] = str(rate)
                delta[side] = str(abs(rate-Decimal(items[0]["paper"])))
                measured_evidence.append(str(path.relative_to(ROOT)))
            assert final_status=="MISMATCH"
            final_values=json.dumps({"DER_percent":actual})
            errors=json.dumps({"DER_percent":delta})
            measurement="Released AMI checkpoint, repeatable SoX 8 kHz, full S=5 raw/oracle counts. Frozen S=4 Strict readings remain in previous_values."
            measured_evidence.extend([str(report_file.relative_to(ROOT)),
                "audit/lseend-background-followup/block3-attribution/device-pair/result.json"])
        if cid == "nemotron-302d0ae782bd5f43":
            measured_evidence += ["audit/resolution-20261207/"+name for name in
                ("nemo-full-comparison.json","nemo-full-rttm.json","nemo-threshold.json",
                 "nemo-linear-cache/comparison.json","nemo-conv-cache/comparison.json")]
            measurement += "; separate controlled 16 GiB run in evidence (excluded from Strict values)"
        if condition["model"] == "nemotron" and condition["dataset"].startswith("NOTSOFAR1 "):
            verification = "audit/resolution-20261207/nemo-vram.json"
            runs = json.loads((ROOT/verification).read_bytes())["native_runs"]
            channel = {"NOTSOFAR1 SC":"nsf-sc", "NOTSOFAR1 MHM":"nsf-mhm"}[condition["dataset"]]
            latency, unit = condition["condition"].split()
            chosen = [r for r in runs if r["channel"] == channel and r["latency"] == latency]
            assert unit == "s" and len(chosen) == 2 and {r["stack"] for r in chosen} == {"cu13","cu12"}
            actual = {name:{} for name in names}
            delta = {name:{} for name in names}
            measured_evidence.append(verification)
            for run in chosen:
                path = ROOT/".artifacts"/run["source"]/"score.json"
                raw = path.read_bytes()
                assert hashlib.sha256(raw).hexdigest() == run["score_sha256"]
                scores = json.loads(raw, parse_float=Decimal)
                assert scores["recordings"] == run["recordings"] == 160
                side = {"cu13":"A","cu12":"B"}[run["stack"]]
                for item in items:
                    key = item["metric"]
                    actual[key][side] = str(scores[key])
                    delta[key][side] = str(abs(scores[key] - Decimal(item["paper"])))
                measured_evidence.append(str(path.relative_to(ROOT)))
            final_values, errors = json.dumps(actual), json.dumps(delta)
            measurement = ("Native CUDA card batch on 16 GB; 160 registered recordings per stack; "
                           "full-precision archived scores verified by hash")
            if channel == "nsf-mhm":
                measurement += "; locally mixed headset inputs, author mixing manifest unverified"
                next_action = "Obtain the headset mix manifest and preparation command used for the NVIDIA evaluation."
            else:
                next_action = ("Compare the author's per-recording posteriors or RTTMs with the native SC runs. "
                               "See audit/nemo-phase-followup/section6/recordings.csv for recording-level attribution.")
        if condition["model"] == "dicow" and cid not in bound:
            nsl = condition["dataset"].startswith("NOTSOFAR")
            stage = "oracle" if condition["condition"].startswith("oracle") else "diar"
            actual = {}
            delta = {}
            for side in ("A", "B"):
                base = CONDITIONS.parent / "dicow"
                if nsl and stage == "diar" and side == "B":
                    path = base / "recovery/verified/nsf-diar-b.json"
                else:
                    path = base / (("nsf" if nsl else "libri3-both") + f"-{stage}-{side.lower()}.json")
                record = json.loads(path.read_text())
                score = Decimal(record["counts"]["errors"]) * 100 / Decimal(record["counts"]["length"])
                assert record["sessions"] == (160 if nsl else 3000)
                actual[side] = str(score)
                delta[side] = str(abs(score - Decimal(items[0]["paper"])))
                measured_evidence.append(str(path.relative_to(ROOT)))
            final_values = json.dumps({"tcpWER_percent": actual})
            errors = json.dumps({"tcpWER_percent": delta})
            outside = max(map(Decimal,delta.values())) > Decimal(items[0]["allowed_tolerance"])
            final_status = "MISMATCH" if outside else "PROTOCOL_UNVERIFIED"
            measurement = ("full measured direct run; outside numeric tolerance" if outside else
                           "full measured direct run; numeric match; frozen protocol binding incomplete")
            if nsl:
                next_action = ("Recover the paper-time evaluation sampler and batch membership. "
                               "See audit/resolution-20261207/dicow-full/comparison.json for the diagnostic output.")
                measured_evidence.extend("audit/resolution-20261207/"+name for name in
                    ("dicow-full/comparison.json","dicow-residual/comparison.json",
                     "dicow-mask/comparison.json","dicow-mask-corpus.json"))
        followup = json.loads(values("followup_A","followup_B","followup_status"))
        if cid == "community-f71bf35e7f4007f1":
            score_path = ROOT / "audit/resolution-20261207/community-cross-score.json"
            if score_path.is_file():
                score = json.loads(score_path.read_bytes())
                assert score["recordings"] == 490 and score["crossed"] == 259
                followup["DER_percent"]["published_pipeline_comparison"] = {
                    "release": score["percentage_points"]["release"],
                    "august": score["percentage_points"]["august"],
                    "crossed_matches": score["crossed"] - len(score["differences"]["partitions"]),
                    "changed_partitions": score["crossed"],
                    "paper_pipeline_revision": score["paper_pipeline_revision"],
                }
                measured_evidence.append(str(score_path.relative_to(ROOT)))
                next_action = "Obtain the pipeline revision used to publish 22.8% and its environment from the authors."
        if cid == "nemotron-302d0ae782bd5f43":
            for name, label in (("nemo-full-comparison.json", "joint_precision"),
                                ("nemo-stable-full-comparison.json", "stable_kernels")):
                path = ROOT/"audit/resolution-20261207"/name
                if path.exists():
                    report = json.loads(path.read_bytes(), parse_float=Decimal)
                    assert report["updates"] == 12385 and len(report["meetings"]) == 16
                    for metric in ("DER_percent", "SCA_percent", "speaker_count_MAE"):
                        followup[metric][label] = {side: str(report["scores"][label+"_"+side][metric]) for side in ("A","B")}
                    relative = str(path.relative_to(ROOT))
                    if relative not in measured_evidence:
                        measured_evidence.append(relative)
        if condition["model"]=="diarizen" and "AISHELL" in condition["dataset"]:
            variant="diarizen-v2" if "4-speaker" in condition["condition"] else "diarizen"
            study=ROOT/"audit/resolution-20261207/diarizen-repeatable.json"
            if study.is_file():
                score=json.loads(study.read_bytes())[variant]
                assert len(score["meetings"])==20
                followup["DER_percent"]["repeatable_SoX"]={
                    "A":score["der"][0],"B":score["der"][1],"meetings":20,
                    "identical_RTTMs":score["byte_identical"], "command":"bash audit/resolution-20261207/diarizen_repeatable.sh"}
                measured_evidence.append(str(study.relative_to(ROOT)))
                measurement+="; repeatable SoX comparison in followup_measurements uses a separately reconstructed input"
            history=study.parent/"diarizen-cross/complete.json"
            if history.is_file():
                measured_evidence.append(str(history.relative_to(ROOT)))
            native=ROOT/"audit/diarizen-v2-followup/full-meeting/complete.json"
            if variant=="diarizen-v2" and native.is_file():
                measured_evidence.append(str(native.relative_to(ROOT)))
                comparison=json.loads(native.read_bytes())
                assert comparison["recordings"]==20
                followup["DER_percent"]["same_PCM_batch_32_CPU"]={
                    side:{key:val for key,val in row.items() if key in ("DER_percent","components_us")}
                    for side,row in comparison["pooled"].items()}
        result.append(dict(condition_id=cid, model=condition["model"], dataset=condition["dataset"],
            condition=condition["condition"], approved_scope=condition["approved"],
            paper_values=values("paper"), previous_values=values("strict_A","strict_B"),
            component_values_at_handoff=values("component_A","component_B"), component_commands=distinct("component_command"),
            final_values=final_values, absolute_error=errors, final_measurement_basis=measurement,
            final_measurement_evidence=json.dumps(measured_evidence),
            tolerance=values("allowed_tolerance"), previous_status=condition["frozen_status"],
            final_status=final_status, registration=distinct("protocol_registration"),
            strict_pass_evidence=f"{BINDINGS.relative_to(ROOT)}#{cid}" if cid in bound else "",
            archived_output_rescore=json.dumps(rescores) if rescores else "",
            revision=distinct("source_commit"), checkpoint_revision=distinct("checkpoint_revision"),
            checkpoint_hashes=distinct("checkpoint_sha256"), environment=distinct("model_environment_locks"),
            dataset_manifest=distinct("dataset_hash_record"), scoring_protocol=distinct("protocol_record"),
            commands=distinct("rerun_command"), original_commands=condition["existing_commands_with_original_scope"],
            evidence=condition["evidence"], metric_evidence=distinct("evidence_path"),
            followup_measurements=json.dumps(followup,ensure_ascii=False),
            followup_evidence=values("followup_evidence_A","followup_evidence_B"),
            next_action=next_action))
    path = (ROOT / "FINAL_REPRODUCTION_LEDGER.csv").resolve()
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=result[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    data = stream.getvalue().encode()
    if not path.exists() or data != path.read_bytes():
        with NamedTemporaryFile(dir=path.parent, delete=False) as pending:
            pending.write(data)
        temp = Path(pending.name)
        temp.chmod(path.stat().st_mode & 0o777 if path.exists() else 0o644)
        temp.replace(path)


if __name__ == "__main__":
    main()
