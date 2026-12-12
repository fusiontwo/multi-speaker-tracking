"""Replay the existing N01 crop through the recording API using at most two CPUs."""
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time


AUDIT = Path(__file__).resolve().parent
BASE = AUDIT.parents[1]
ART = BASE / ".artifacts"
DATA = ART / "outputs/uma16-inference-20261203/attempt-qtqd2_52"
ADAPTER = BASE / "research_baseline/inference/dixtral_recording.py"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def child(work):
    sys.path.insert(0, str(BASE))
    from research_baseline.inference.dixtral_recording import run

    started = time.monotonic()
    audio = work / "uma16-16s.wav"
    transcript = run(audio, DATA / "diarizen.rttm", conditioning="estimated")
    elapsed = time.monotonic() - started
    write_json(work / "transcript.json", transcript)
    import torch

    assert transcript["speakers"] == ["0", "1"]
    assert list(transcript["per_speaker"]) == transcript["speakers"]
    assert all(isinstance(text, str) for text in transcript["per_speaker"].values())
    assert any(transcript["per_speaker"].values())
    assert transcript["conditioning"] == "estimated" and transcript["audio_seconds"] == 16
    assert transcript["activity_sha256"] == digest(DATA / "diarizen.rttm")
    assert not torch.cuda.is_available() and torch.get_num_threads() <= 2
    assert len(os.sched_getaffinity(0)) <= 2
    write_json(work / "timing.json", dict(
        api_seconds=elapsed, api_rtf=elapsed / 16, peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cpu_affinity=sorted(os.sched_getaffinity(0)), torch_threads=torch.get_num_threads(),
        cuda_available=torch.cuda.is_available(), python=sys.version.split()[0],
        packages={name: version(name) for name in ("torch", "transformers", "mistral-common", "soundfile", "numpy")},
    ))


def contract_checks(work, env, python):
    # Exercise input validation and empty activity in a separate, model-free process.
    subprocess.run([python, "-IB", __file__, "checks", work], env=env, cwd=work, check=True)


def checks(work):
    sys.path.insert(0, str(BASE))
    from research_baseline.inference.dixtral_recording import run

    audio = work / "uma16-16s.wav"
    rttm = work / "check.rttm"
    rttm.write_text("# empty activity\n")
    for mode in ("oracle", "estimated"):
        result = run(audio, rttm, conditioning=mode)
        assert result["conditioning"] == mode and result["speakers"] == [] and result["per_speaker"] == {}
    tests = [
        ("conditioning", audio, "guess", ""),
        ("mono", DATA / audio.name, "estimated", ""),
        ("wrong recording", audio, "estimated", "SPEAKER different 1 0 1 <NA> <NA> s <NA> <NA>"),
        ("out of bounds", audio, "oracle", "SPEAKER uma16-16s 1 15 2 <NA> <NA> s <NA> <NA>"),
        ("invalid interval", audio, "estimated", "SPEAKER uma16-16s 1 nan 1 <NA> <NA> s <NA> <NA>"),
    ]
    errors = {}
    for name, wav, mode, text in tests:
        rttm.write_text(text)
        try:
            run(wav, rttm, conditioning=mode)
        except ValueError as exc:
            errors[name] = str(exc)
        else:
            raise AssertionError(f"{name} was accepted")
    write_json(work / "checks.json", dict(empty_oracle=True, empty_estimated=True, refused=errors))


def main():
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:2])
    python = ART / "env/dixtral/bin/python"
    crop = DATA / "uma16-16s.wav"
    activity = DATA / "diarizen.rttm"
    prior = BASE / "audit/uma16-inference-20261203/metrics.json"
    earlier = json.loads(prior.read_bytes())
    producer = earlier["results"]["diarizen"]
    crop_hash, activity_hash = digest(crop), digest(activity)
    assert producer["exit_code"] == 0 and producer["input_sha256"] == crop_hash
    assert producer["output_sha256"] == activity_hash and producer["command"][-2:] == ["--uma16-channels", "7"]
    with tempfile.TemporaryDirectory(dir=AUDIT) as temp:
        work = Path(temp)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
                   OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", RAYON_NUM_THREADS="1",
                   TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                   HF_HUB_DISABLE_TELEMETRY="1", WANDB_MODE="disabled", TMPDIR=temp,
                   HF_HOME=str(work / "hf"), HF_MODULES_CACHE=str(work / "hf-modules"),
                   XDG_CACHE_HOME=str(work / "cache"), MPLCONFIGDIR=str(work / "mpl"),
                   NUMBA_CACHE_DIR=str(work / "numba"), TORCH_HOME=str(work / "torch"))
        mono = work / crop.name
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "1", "-i", crop,
                        "-filter_threads", "1", "-af", "pan=1c|c0=c7", "-c:a", "pcm_s32le", mono],
                       env=env, check=True)
        contract_checks(work, env, python)
        started = time.monotonic()
        subprocess.run([python, "-IB", __file__, "child", work], env=env, cwd=work, check=True)
        cold = time.monotonic() - started
        timing = json.loads((work / "timing.json").read_bytes())
        timing.update(cold_process_seconds=cold, cold_process_rtf=cold / 16)
        transcript = json.loads((work / "transcript.json").read_bytes())

        pin = json.loads((BASE / "locks/hub.json").read_bytes())["dixtral"]
        snapshot = ART / "hub" / ("models--" + pin["id"].replace("/", "--")) / "snapshots" / pin["revision"]
        weights = {name: digest(snapshot / name) for name in pin["files"]}
        for name, entry in pin["files"].items():
            assert (snapshot / name).stat().st_size == entry["bytes"]
            if "sha256" in entry:
                assert weights[name] == entry["sha256"]
            else:
                assert subprocess.check_output(["git", "hash-object", snapshot / name], text=True).strip() == entry["blob"]
        source = ART / "src/dixtral"
        commit = subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip()
        subprocess.run(["git", "-C", source, "diff", "--quiet", "HEAD", "--", "demo/pipeline.py", "src"], check=True)
        assert commit == json.loads((BASE / "locks/sources.json").read_bytes())["dixtral"]["commit"]
        evidence = dict(
            episode=earlier["episode"], source_content_start_frame=earlier["content_start_frame"],
            episode_source_sha256_from_producer=earlier["input_sha256"], crop=str(crop.relative_to(BASE)),
            crop_sha256=crop_hash, mono_sha256=digest(mono), hardware_channel_zero_based=7,
            audio_seconds=16, sample_rate=16000, activity=str(activity.relative_to(BASE)),
            activity_sha256=activity_hash, activity_turns=producer["turns"], producer=producer["command"],
            producer_metrics_sha256=digest(prior), conditioning=transcript["conditioning"],
            source_commit=commit, demo_sha256=digest(source / "demo/pipeline.py"),
            adapter_sha256=digest(ADAPTER), replay_sha256=digest(Path(__file__)), model=pin["id"],
            revision=pin["revision"], model_files_sha256=weights, transcript_sha256=digest(work / "transcript.json"),
            timing=timing, contract_checks=json.loads((work / "checks.json").read_bytes()))
        write_json(work / "result.json", evidence)
        for name in ("transcript.json", "result.json"):
            (work / name).replace(AUDIT / name)
        print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    elif sys.argv[1] == "checks":
        checks(Path(sys.argv[2]))
    elif sys.argv[1] == "child":
        child(Path(sys.argv[2]))
