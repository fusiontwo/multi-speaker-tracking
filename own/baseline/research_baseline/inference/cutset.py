"""Inspect an official ASR cutset contract, or dispatch it with --run.

Dataset names select complete, local evaluation manifests. Oracle conditioning
uses annotated speaker identities and activity. Estimated DiCoW uses the chosen
installation's DiariZen RTTMs. The native scorers need reference words. During
generation DiCoW uses cut/speaker IDs and Dixtral uses its fixed ASR prompt.
Both long-form trainers remove labels before calling the generator.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


BASE = Path(__file__).resolve().parents[2]
ART = (BASE / ".artifacts").resolve()
EVIDENCE = BASE / "evidence/inputs"

# dicow_official_full needs a completed production roster for the whole split.
DICOW = {
    "ami-sdm": "ami/ami-sdm_cutset_test",
    "ami-ihm": "ami/ami-ihm-mix_cutset_test",
    **{f"lsmix-{n}": f"librispeechmix/librispeechmix_cutset_test-clean-{n}mix" for n in (1, 2, 3)},
    "libri2-clean": "librimix/librimix_cutset_libri2mix_test-clean",
    "libri2-both": "librimix/librimix_cutset_libri2mix_test-clean_noisy",
    "libri3-clean": "librimix/librimix_cutset_libri3mix_test-clean",
}
DIXTRAL = {
    "ami-sdm": "AMI SDM", "nsf": "NOTSOFAR-1 Small-SDM", "lsmix-1": "LibriSpeechMix 1 speaker",
    "lsmix-2": "LibriSpeechMix 2 speakers", "lsmix-3": "LibriSpeechMix 3 speakers",
}
DATASETS = {"dicow": DICOW, "dixtral": DIXTRAL}
SEGMENT_FIELDS = {"id", "recording_id", "speaker", "start", "duration", "channel"}


def _read(path):
    return json.loads(path.read_bytes())


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _command(script, *args):
    return [sys.executable, "-B", str(BASE / "tools" / script), *args]


def _run(command):
    # Start from the native ASR defaults, independent of shell experiment overrides.
    env = {key: os.environ[key] for key in ("HOME", "PATH", "LANG", "TMPDIR", "CUDA_VISIBLE_DEVICES")
           if key in os.environ}
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run(command, cwd=BASE, env=env, check=True)


def _remove_segments(cut, *, estimated):
    for segment in cut.pop("supervisions", []):
        if estimated and set(segment) != SEGMENT_FIELDS:
            raise ValueError("estimated supervisions must contain only RTTM segment fields")
    for track in cut.get("tracks", []):
        _remove_segments(track["cut"], estimated=estimated)


def _check_masks(reference, masks):
    # RTTM conversion may replace supervisions only, including inside MixedCut tracks.
    with gzip.open(reference, "rt") as refs, gzip.open(masks, "rt") as estimates:
        for ref, est in zip(map(json.loads, refs), map(json.loads, estimates), strict=True):
            _remove_segments(ref, estimated=False)
            _remove_segments(est, estimated=True)
            if est != ref:
                raise ValueError("estimated cut IDs, order or recording metadata differ from reference")


def _receipt(path, run, side, script):
    record = _read(path)
    if (record.get("passed") is not True or record.get("whole_condition") is not True
            or record.get("run") != run or record.get("installation") != side
            or record.get("tool_sha256") != _digest(BASE / "tools" / script)):
        raise ValueError(f"invalid official receipt: {path}")
    return record


def dispatch(model, dataset, conditioning, *, installation="a", execute=False):
    """Return a JSON-compatible plan. Only execute=True may invoke the native runners."""
    if model not in DATASETS or dataset not in DATASETS[model]:
        raise ValueError(f"unsupported official dataset for {model}: {dataset}")
    if conditioning not in ("oracle", "estimated") or installation not in ("a", "b"):
        raise ValueError("expected oracle/estimated conditioning and installation a/b")
    if model == "dixtral" and conditioning != "oracle":
        raise ValueError("the official Dixtral ASR runner supports oracle conditioning only")

    estimated = conditioning == "estimated"
    commands = []
    plan = dict(scope="official-manifest evaluation", model=model, dataset=dataset,
                conditioning=conditioning, installation=installation,
                activity_source="DiariZen RTTM" if estimated else "reference speaker activity and IDs",
                commands=commands)
    if model == "dixtral":
        spec = _read(EVIDENCE / "dixtral-asr-protocol.json")["table_3"][DIXTRAL[dataset]]
        reference = ART / "data/manifests" / spec["manifest"]
        expected = spec["cutset_sha256"]
    else:
        mode = "diar-direct" if estimated else "oracle"
        run = f"dicow-{dataset}-{mode}-ctc-native"
        roster = _read(ART / "outputs" / run / "cutsets.json")
        if bool(roster["diar"]) != estimated:
            raise ValueError("production roster conditioning differs from requested mode")
        reference = ART / "data/manifests" / (DICOW[dataset] + ".jsonl.gz")
        expected = roster["ref"]
    if _digest(reference) != expected:
        raise ValueError(f"official reference cutset digest mismatch: {reference}")
    plan.update(reference_manifest=str(reference), reference_sha256=expected)

    if model == "dixtral":
        side = ["--independent"] if installation == "b" else []
        commands.append(_command("run_dixtral_asr.py", "--pinned-runtime", *side, dataset))
        role = "independent" if installation == "b" else "primary"
        plan["result"] = str(ART / "outputs" / f"dixtral-asr-torch210-{dataset}-{role}" / "score.json")
        if execute:
            _run(commands[0])
        return plan

    suffix = "-b" if installation == "b" else ""
    args = (run, "--installation", installation)
    mask_digest = None
    if estimated:
        driver = EVIDENCE / f"dicow-official-diarizen-driver{suffix}-{run}.json"
        commands.append(_command("dicow_official_diar.py", *args))
        plan["driver_receipt"] = str(driver)
        if execute and not driver.exists():
            _run(commands[0])
        if driver.exists() or execute:
            record = _receipt(driver, run, installation, "dicow_official_diar.py")
            if (record.get("split") != dataset or record.get("model") != "BUT-FIT/diarizen-wavlm-large-s80-md"
                    or record.get("manifest") != str(reference) or record.get("manifest_sha256") != expected):
                raise ValueError("DiariZen driver receipt belongs to a different input")
            masks = Path(record["diar_manifest"]).resolve()
            output = ART / "outputs" / f"dicow-official-diarizen-{installation}-{dataset}"
            if (masks.parent.parent != output or not masks.parent.match("attempt-[0-9]*")
                    or masks.name != reference.name or _digest(masks) != record["diar_manifest_sha256"]):
                raise ValueError("estimated mask path or digest differs from the official driver contract")
            _check_masks(reference, masks)
            mask_digest = record["diar_manifest_sha256"]
            plan.update(estimated_manifest=str(masks), estimated_sha256=mask_digest)

    full = EVIDENCE / f"dicow-official-full{suffix}-{run}.json"
    commands.append(_command("dicow_official_full.py", *args))
    plan["result"] = str(full)
    if execute:
        if not full.exists():
            _run(commands[-1])
        record = _receipt(full, run, installation, "dicow_official_full.py")
        if record["manifest_sha256"] != expected or record["diarization_manifest_sha256"] != mask_digest:
            raise ValueError("official decode receipt differs from selected conditioning")
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    models = parser.add_subparsers(dest="model", required=True)
    for model, datasets in DATASETS.items():
        sub = models.add_parser(model, allow_abbrev=False,
            epilog=(f"For one recording use {model} WAV OUTPUT.json --activity-rttm SPEAKERS.rttm "
                    "--conditioning oracle|estimated. Add --uma16-channels INDEX for a 16-channel WAV."
                    + (" For an explicitly masked long-form single recording, use --respect-frame-mask."
                       if model == "dicow" else "")))
        sub.add_argument("dataset", choices=sorted(datasets))
        modes = ("oracle", "estimated") if model == "dicow" else ("oracle",)
        sub.add_argument("--conditioning", required=True, choices=modes)
        sub.add_argument("--installation", choices=("a", "b"), default="a")
        sub.add_argument("--run", action="store_true", help="execute or reuse the native offline evaluation (GPU for fresh decoding)")
    args = parser.parse_args(argv)
    try:
        plan = dispatch(args.model, args.dataset, args.conditioning, installation=args.installation, execute=args.run)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(plan, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
