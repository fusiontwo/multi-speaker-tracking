"""Rehash native assets, score inputs and all sixteen reviewed claims against a frozen audit bundle."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

from common.file_hash import sha256_file
from scripts.reproduction_assets import tree_checksum


def verify(directory):
    directory = directory.resolve().relative_to(Path.cwd())
    sources = json.loads((directory/"weights_with_ls_domains.json").read_text())
    grades = json.loads((directory/"grades.json").read_text())["Track_A"]
    with (directory/"measured_conditions.csv").open() as stream:
        measured = list(csv.DictReader(stream))
    if len(grades) != 16 or {row["model"] for row in measured} != set(grades):
        raise ValueError("Model roster changed")
    assets = {}
    for row in sources:
        name = row["path"]
        if name not in assets:
            path = Path(name)
            assets[name] = tree_checksum(path) if path.is_dir() else sha256_file(path)
        if assets[name] != row["expected"] or assets[name] != row["actual"]:
            raise ValueError(f"Changed model input: {name}")
    proofs = {}
    def check(name, expected):
        if name not in proofs:
            proofs[name] = sha256_file(name)
        if proofs[name] != expected:
            raise ValueError(f"Changed evidence: {name}")
    for claim in grades.values():
        for name, expected in claim["evidence_sha256"].items():
            check(name, expected)
    for row in measured:
        check(row["evidence"], row["evidence_sha256"])
        if row["grade"] != grades[row["model"]]["grade"]:
            raise ValueError(f"Score grade disagrees with ledger: {row['model']}")
    spatial_evidence = grades["spatiospectral_diarization"]["evidence_sha256"]
    clock_path = directory/"libriwasn_compact_reference_clock_native.json"
    if str(clock_path) in spatial_evidence:
        clock = json.loads(clock_path.read_text())
        prior = json.loads((directory/"libriwasn_compact_reference_clock.json").read_text())
        independently_measured = json.loads((directory/"libriwasn_200_ov40_device_timing_verified.json").read_text())
        if (clock["paper_comparison_eligible"] or set(clock["native_scores"]) != {"mapped","original"}
                or any(clock[k] != prior[k] for k in ("hypothesis_sha256","recording","trajectory_sha256","scores"))
                or clock["clock_trial_sha256"] != independently_measured["trial_sha256"]):
            raise ValueError("Inconsistent LibriWASN clock measurements")
        check(str(directory/"libriwasn_200_ov40_device_timing.json"), clock["clock_trial_sha256"])
        for metric in clock["native_scores"].values():
            for name, expected in metric["sha256"].items():
                check(str(clock_path.with_suffix("")/name), expected)
    wasn_scores = [directory/"libriwasn_200_compact_ov40/score.json",
                   *(directory/"libriwasn_device_verification"/"200"/setup/"score.json" for setup in ("compact","distributed"))]
    for path in wasn_scores:
        if str(path.resolve().relative_to(Path.cwd())) not in spatial_evidence:
            continue
        result = json.loads(path.read_text())
        base = directory/"libriwasn_inference"/result["room"]/result["setup"]
        if set(result["verified_inputs"]) != set(result["prediction_receipts"]):
            raise ValueError("Missing LibriWASN input evidence")
        for sid, receipt in result["prediction_receipts"].items():
            run = base/sid
            check(str(run/"complete.json"), receipt)
            check(str(run/"database.json"), result["verified_inputs"][sid]["database_sha256"])
            for name, expected in json.loads((run/"complete.json").read_text())["outputs"].items():
                check(str(run/name), expected)
            check(str(run/f"diarization_targets_libriwasn{result['room']}.rttm"),
                  "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855")
        for condition in result["results"].values():
            for metric in condition.values():
                if metric is not None:
                    for name, expected in metric["sha256"].items():
                        check(str(path.parent/name), expected)
    for condition in ("0S", "0L"):
        condition_path = directory/"libricss_blind_no_overlap"/(condition+".json")
        if str(condition_path.resolve().relative_to(Path.cwd())) not in spatial_evidence:
            continue
        scores = json.loads(condition_path.read_text())
        if (scores["complete_published_condition"] != condition or scores["blind_inputs_verified"] != 10
                or set(scores["audited_repeats"]) != set(scores["meetings"]) or len(scores["meetings"]) != 10):
            raise ValueError(f"Incomplete blind LibriCSS condition {condition}")
        for pair in scores["audited_repeats"].values():
            for name, expected in pair["source_files_sha256"].items():
                check(name, expected)
    corrected = directory / "dicow_mask_correction.json"
    ali_partitions = directory/"ali_full_wave_grid_verification.json"
    if str(ali_partitions) in grades["beyond_der"]["evidence_sha256"]:
        report = json.loads(ali_partitions.read_text())
        source = json.loads((directory/"ali_publisher_train_roster_comparison.json").read_text())
        train = report["splits"]["train"]
        if (set(source["cuts_by_session"]) != set(train["recordings"]) or
                source["publisher_receipt_sha256"] != train["receipt_sha256"]
                or train["sessions"] != 209 or train["paper_sessions"] != 212
                or any(x["shared_sessions"] or any(x["shared_audio"].values()) for x in report["overlap"].values())):
            raise ValueError("AliMeeting Far train roster or leakage check changed")
        for split, entry in report["splits"].items():
            name = "ali_far_test_native_refs.json" if split == "test" else f"ali_original_{split}.json"
            check(str(directory/name), entry["receipt_sha256"])
        joint = directory/"beyond_ami_vox_ramc_aishell_sdm_ali"
        identity = json.loads((joint/"audio_identity.json").read_text())
        cohort = json.loads((joint/"cohort.json").read_text())
        with gzip.open(joint/"train_dev.jsonl.gz", "rb") as archive:
            manifest = hashlib.file_digest(archive, "sha256").hexdigest()
        if (manifest != identity["train_dev_manifest_sha256"] or manifest != cohort["combined_sha256"]
                or identity["cross_split_duplicates"] or identity["train_dev_recordings"] != 1218
                or identity["held_out_test_recordings"] != 347):
            raise ValueError("Changed six-domain Beyond DER inputs or incomplete leakage check")
    if any(Path(p).resolve() == corrected.resolve() for p in grades["dicow"]["evidence_sha256"]):
        result = json.loads(corrected.read_text())
        for row in result["sessions"].values():
            check(row["archived_path"], row["archived_sha256"])
            check(row["scored_path"], row["scored_sha256"])
            for recording in row["fresh_decodes"]:
                check(recording["path"], recording["sha256"])
    ihm = directory/"community_ihm_verified.json"
    aishell = directory/"community_aishell_acoustic_comparison.json"
    if str(aishell) in grades["pyannote_community1"]["evidence_sha256"]:
        comparison = json.loads(aishell.read_text())
        for i, folder in enumerate(("community_aishell","community_aishell_reverse")):
            check(str(directory/(folder+".log")), comparison["inference_logs_sha256"][i])
            check(str(directory/(folder+"_score.json")), comparison["score_sha256"][i])
            check(str(directory/(folder+"_nist.json")), comparison["runs"][i]["nist_sha256"])
            for sid, row in comparison["meetings"].items():
                for ext, key in (("rttm","rttm_sha256"),("json","output_sha256")):
                    check(str(directory/folder/(sid+"."+ext)), row[key][i])
    if any(Path(name).resolve() == ihm.resolve() for name in grades["pyannote_community1"]["evidence_sha256"]):
        trial = json.loads(ihm.read_text())
        for sid, meeting in trial["meetings"].items():
            for device, run in zip(("cpu","gpu"),meeting["runs"],strict=True):
                path = directory/f"community_ihm_{device}"/(sid+".json")
                check(str(path.resolve().relative_to(Path.cwd())),run["output_sha256"])
    patse = directory/"patse_completed72_inputs_vad.json"
    if any(Path(name).resolve() == patse.resolve() for name in grades["patse"]["evidence_sha256"]):
        extractions = json.loads(patse.read_text())
        if len(extractions["meetings"]) != extractions["recordings"]:
            raise ValueError("Incomplete PATSE extraction receipt")
        for key, recording in extractions["meetings"].items():
            name = directory.parent/"patse_full"/(Path(key).stem+".json")
            check(str(name.resolve().relative_to(Path.cwd())), recording["prediction_sha256"])
    near = directory/"nemo_ali_near_card_and_paper.json"
    if any(Path(name).resolve() == near.resolve() for name in grades["nemotron3_diarization"]["evidence_sha256"]):
        native = json.loads(near.read_text())
        for latency, condition in native["results"].items():
            run = (directory.parent/"nemo_latency"/("ali-near_"+latency)).resolve().relative_to(Path.cwd())
            check(str(run/"author.log"),condition["author_log_sha256"])
            check(str(run/"score.json"),condition["native_score_sha256"])
            rttms = json.loads((run/"score.json").read_text())["hypothesis_sha256"]
            if set(rttms) != {sid+".rttm" for sid in native["meetings"]}:
                raise ValueError("Incomplete native AliMeeting Near outputs")
            for name, expected in rttms.items():
                check(str(run/"rttm"/name),expected)
    additional = directory/"local_training_checkpoints.json"
    training = json.loads(additional.read_text()) if additional.is_file() else []
    for row in training:
        name = row["path"]
        ref = row["receipt"]
        value = json.loads(Path(ref).read_text())
        for key in row["receipt_keys"]:
            value = value[key]
        if row["model"] not in grades or value != row["sha256"] or sha256_file(name) != value:
            raise ValueError(f"Training checkpoint disagrees with its execution receipt: {name}")
        assets[name] = value
        if ref not in proofs:
            proofs[ref] = sha256_file(ref)
    tracked = set(subprocess.check_output(["git","ls-files","-z","--",*proofs]).decode().split("\0"))
    if set(proofs)-tracked:
        raise ValueError(f"Untracked measurement evidence: {sorted(set(proofs)-tracked)}")
    files = ["weights_with_ls_domains.json", "grades.json", "measured_conditions.csv", "sources.json"]
    if training:
        files.append(additional.name)
    return dict(revision=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(), models=len(grades),
                grade_counts=dict(Counter(v["grade"] for v in grades.values())), active_asset_entries=len(sources),
                additional_training_checkpoint_paths=len(training),
                distinct_asset_paths=len(assets), measurement_rows=len(measured), committed_evidence_paths=len(proofs),
                bundle_sha256={name:sha256_file(directory/name) for name in files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    result = verify(args.directory)
    with args.out.open("x") as output:
        json.dump(result,output,indent=2)
        output.write("\n")
    print(json.dumps(result))
