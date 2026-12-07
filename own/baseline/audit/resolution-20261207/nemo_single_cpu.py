"""Run one complete registered AMI recording through the GPU-free research CLI."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(here))
from nemo_rttm_changes import compare, micros


def sha(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def main(repeat=False):
    reg = json.loads((here.parent / "nemo-phase-followup/card-gpu/registration.json").read_bytes())
    recording, = [r for r in reg["channels"]["sdm"]["rows"] if r["id"] == "IS1009a"]
    audio = root / ".artifacts/outputs/nemo-official-cu13-sdm-30.4/IS1009a.wav"
    assert sha(audio) == recording["audio_sha256"]
    dest = here / "nemo-single-cpu"
    dest.mkdir(exist_ok=True)
    if repeat:
        previous = json.loads((dest/"result.json").read_bytes())
        assert previous["audio_sha256"] == sha(audio) and previous["rttm_sha256"] == sha(dest/"IS1009a.rttm")
    with TemporaryDirectory(dir=dest) as temporary:
        tmp = Path(temporary)
        output = tmp / "IS1009a.rttm"
        command = ["python3","-Bm","research_baseline.inference","nemotron",str(audio),str(output),"--latency","30.4"]
        subprocess.run(["/usr/bin/time","-f","%e %M","-o",str(tmp/"usage"),*command],
                       cwd=root, env=dict(os.environ,CUDA_VISIBLE_DEVICES=""), check=True)
        elapsed, rss = (tmp / "usage").read_text().split()
        turns = output.read_text().splitlines()
        assert turns
        speakers = set()
        end = 0.
        for line in turns:
            kind, uid, channel, start, duration, _, _, speaker, _, _ = line.split()
            assert (kind, uid, channel) == ("SPEAKER",recording["id"],"1")
            start, duration = float(start), float(duration)
            assert math.isfinite(start + duration) and start >= 0 and duration > 0
            end = max(end, start + duration)
            speakers.add(speaker)
        assert 0 < len(speakers) <= 8
        published = dest / output.name
        gpu = audio.parent / "rttm" / output.name
        comparison = compare([gpu,output], (0,micros(recording["duration"])))
        report = dict(recording=recording["id"], duration_seconds=recording["duration"], audio_sha256=sha(audio),
                      model_sha256=reg["checkpoint_sha256"], command=[*command[:4],str(audio.relative_to(root)),
                      str(published.relative_to(root)),*command[-2:]], device="cpu", cuda_visible_devices="",
                      elapsed_seconds=float(elapsed), process_peak_rss_kib=int(rss), rttm_sha256=sha(output),
                      turns=len(turns), speakers=len(speakers), last_turn_end=end,
                      seconds_beyond_audio=max(0.,end-recording["duration"]),
                      comparison_to_archived_gpu_batch=dict(gpu_rttm=str(gpu.relative_to(root)), **comparison))
        if repeat:
            report["repeat_of"] = sha(dest/"result.json")
            report["byte_equal_to_first_cpu_run"] = output.read_bytes() == published.read_bytes()
            report["comparison_to_first_cpu_run"] = compare([published,output], (0,micros(recording["duration"])))
            published = dest/"repeat"/output.name
            report["command"][-3] = str(published.relative_to(root))
        published.parent.mkdir(exist_ok=True)
        (tmp / "result.json").write_text(json.dumps(report,indent=2) + "\n")
        output.replace(published)
        (tmp / "result.json").replace(published.parent / "result.json")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeat", action="store_true", help="compare a new process to the saved CPU run")
    main(parser.parse_args().repeat)
