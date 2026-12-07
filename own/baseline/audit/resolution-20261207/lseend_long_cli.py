"""Verify the recurrent public CLI against the archived 49-minute AMI streaming run."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import wave

here = Path(__file__).resolve().parent
root = here.parents[1]
art = root / ".artifacts"


def digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda:stream.read(1048576),b""):
            h.update(block)
        return h.hexdigest()


def verify():
    native = art/"outputs/lseend-streaming-test/EN2002c"
    prior = json.loads((native/"recording.json").read_bytes())
    assert digest(native/"EN2002c.h5")==prior["posterior_sha256"]
    raw = art/"data/ami/ihm/EN2002c.Mix-Headset.wav"
    assert digest(raw) == prior["raw_sha256"]
    with TemporaryDirectory() as temp:
        folder = Path(temp)
        audio = folder/"EN2002c.wav"
        render = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(raw),
                  "-af", "aresample=8000:resampler=soxr", "-c:a", "pcm_s16le", str(audio)]
        subprocess.run(render, check=True)
        assert digest(audio) == prior["pcm_8k_wav_sha256"]
        with wave.open(str(audio)) as source:
            seconds = source.getnframes()/source.getframerate()
        command = ["python3","-Bm","research_baseline.inference","lseend",str(audio),str(folder/"EN2002c.rttm"),"--streaming"]
        subprocess.run(["/usr/bin/time","-f","%e %M","-o",str(folder/"time"),*command],cwd=root,check=True)
        subprocess.run([sys.executable,"-IB",str(root/"research_baseline/lseend_to_rttm.py"),str(native),
                        str(folder/"expected")],check=True)
        expected = (folder/"expected/EN2002c.rttm").read_bytes()
        actual = (folder/"EN2002c.rttm").read_bytes()
        first = set(expected.splitlines())
        second = set(actual.splitlines())
        elapsed,peak = (folder/"time").read_text().split()
        report = dict(recording=audio.stem, seconds=seconds, input_sha256=digest(audio),
                      native_posterior_sha256=prior["posterior_sha256"],native_frames=prior["frames"],
                      byte_equal=actual==expected,native_rttm_sha256=hashlib.sha256(expected).hexdigest(),
                      cli_rttm_sha256=hashlib.sha256(actual).hexdigest(),turns=len(actual.splitlines()),
                      unique_native_turns_only=len(first-second),unique_cli_turns_only=len(second-first),
                      elapsed_seconds=float(elapsed),peak_rss_kib=int(peak),raw_sha256=prior["raw_sha256"],
                      render_command=[*render[:-1],"EN2002c.wav"],
                      command=[*command[:4],"EN2002c.wav","EN2002c.rttm","--streaming"])
    (here/"lseend-long-cli.json").write_text(json.dumps(report,indent=1)+"\n")
    if not report["byte_equal"]:
        raise ValueError("CLI output differs from the native streaming run")


if __name__=="__main__":
    verify()
