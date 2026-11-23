"""Index original prediction, activity, timing, microphone, and evaluation records used here."""

from pathlib import Path
import subprocess, platform, importlib.metadata as pkg
from collections import defaultdict
from common import BASE, MAN, OLD, MET, read, lines, sha, js, save
from derive import csv
import pandas as pd


def main():
    roles = defaultdict(set)

    def add(tag, *paths):
        for p in paths:
            f = Path(p).resolve()
            assert f.is_file(), f
            roles[f].add(tag)

    add(
        "manifest",
        MAN,
        MET / "final_implementation_audit/checkpoints.json",
        MET / "final_implementation_audit/qualification.csv",
    )
    sessions = lines(MAN)
    for s in sessions:
        if s["utterances"]:
            source = s["utterances"][0].get("annotation_source")
            if source and Path(source).is_file():
                add("reference annotation", source)
    for f in csv("00_inventory/census_sources.csv").source.unique():
        add("census posterior or segments", f)
    for f in csv("00_inventory/diarization_sources.csv").file:
        add("estimated activity", f)
    for f in csv("01_failure_landscape/core_der_by_meeting.csv.gz").file.unique():
        add("six-model figure DER", f)
    for f in csv("00_inventory/mcorec_rosters.csv").file:
        add("roster count", f)
    cohort_plan = MET / "independent_audit/arraydps/meetings/protocol.json"
    add(
        "common-clip roster and nominal array geometry",
        cohort_plan,
        MET / "phasecoder_probe_all_test/geometry.json",
        BASE / "vendor/notsofar_challenge/utils/mic_array_model.py",
    )
    by_session = {r["session"]: r for r in sessions if r["dataset"] == "notsofar"}
    for c in read(cohort_plan)["cases"]:
        if c["dataset"] == "notsofar":
            rec = next(r for r in by_session[c["session"]]["recordings"] if r["recording"] == c["recording"])
            add("seven-channel common-clip audio", *rec["audio_paths"])
    add("official roster", MET / "mcorec_roster/target_rosters.jsonl")
    for f in csv("05_model_complementarity/matched_turns.csv.gz").source.unique():
        add("matched hypotheses", f)
    for i in range(36):
        d = MET / "independent_audit/arraydps/meetings" / f"case_{i:02}"
        add("sampler cost", d / "separator/run.json", d / "score.json")
    for f in csv("03_spatial_effectiveness/spatialnet_words.csv.gz").source.unique():
        add("SpatialNet hypotheses", f)
    add(
        "Kaldi inputs and hypotheses",
        MET / "libricss_original_asr_test/inputs.jsonl",
        MET / "libricss_original_asr_test/predictions.jsonl",
    )
    for f in csv("08_case_studies/source_ranges.csv").file.unique():
        add("synchronized exemplar waveform", f)
    for f in csv("06_recoverability/target_probe.csv.gz").source.unique():
        add("oracle probe waveform", f)
    for f in csv("01_failure_landscape/estimated_path_words.csv.gz").source_words.unique():
        add("estimated RTTM ASR", f, Path(f).parent / "inputs.jsonl", Path(f).parents[1] / "estimated.rttm")
    for f in csv("04_channel_ablation/channel_turns.csv.gz").source.unique():
        if not Path(f).name.startswith("wide_"):
            add("predecessor segment output", f)
    for f in csv("tables/array_sources.csv").reference.unique():
        add("isolated source image", f)
    for f in csv("tables/array_sources.csv").output.unique():
        add("ArrayDPS output", f)
    add(
        "physical measurement",
        MET / "phasecoder_probe_all_test/predictions.jsonl",
        MET / "phasecoder_probe_all_test/protocol.json",
        MET / "phasecoder_rsl_test/colab_whole/active_frames.csv.gz",
        OLD / "bearing_plan.json",
    )
    for p in read(OLD / "bearing_plan.json")["sources"]:
        add("PATSE dry target or interference", p)
    for f in ["spatial_channel_budget.jsonl", "spatial_channel_random.jsonl"]:
        add("recording purchases", BASE / "results/recovery_oracle" / f)
    for p in [
        "estimated_spatial_budget/completion.json",
        "estimated_spatial_channels/commands.json",
        "estimated_spatial_full/process_recovery/audit.json",
        "estimated_spatial_channels/plan.json",
        "espnet_libricss_sc_test/predictions.jsonl",
        "espnet_libricss_sc_test/evaluation/metrics.jsonl",
    ]:
        add("recording cost or SC input", MET / p)
    add("matched crop purchases", OLD / "all_action_policies.csv.gz")
    r = BASE / "results/research_direction"
    add(
        "prior observation",
        r / "auxiliary_reliability/candidate_scores.csv.gz",
        r / "auxiliary_reliability/historical95_evidence.csv",
        r / "return_events.csv",
    )
    for name in "ABC":
        add("prior SCOPE events", BASE / f"results/scope/evaluation/{name}_events.json")
    add(
        "organizer recognizer config",
        BASE / "vendor/notsofar_challenge/configs/inference/inference_v1.yaml",
    )
    registry = pd.DataFrame(
        dict(role=" | ".join(sorted(roles[p])), path=str(p), bytes=p.stat().st_size, sha256=sha(p))
        for p in sorted(roles)
    )
    save(registry, "00_inventory/source_index.csv")
    js(
        dict(
            base_revision="4b18831baaba68acb6fbe43d428528b2e98fce4a",
            seed=20261123,
            bootstrap_draws=2000,
            environment=read(MET / "final_implementation_audit/environment.json"),
            plotting={
                k: pkg.version(k) for k in ["matplotlib", "numpy", "pandas", "scipy", "soundfile", "meeteval"]
            },
            accelerator=subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                text=True,
            ).strip(),
            platform=platform.platform(),
            input_files=len(registry),
        ),
        "reproduction/environment.json",
    )


if __name__ == "__main__":
    main()
