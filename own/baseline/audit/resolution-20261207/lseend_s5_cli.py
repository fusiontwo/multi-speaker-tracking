"""Compare the five-slot recording CLI to the archived five-slot AMI development prediction."""
import json
import hashlib
from pathlib import Path
import subprocess
import sys
import wave
from tempfile import TemporaryDirectory

here=Path(__file__).resolve().parent
root=here.parents[1]
base=root/".artifacts/outputs/lseend-paperfaithful-20261202/A"
recording="TS3004b"


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as data:
        for block in iter(lambda: data.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def verify():
    audio=base/"data-dev"/(recording+".wav")
    archive=base/"run-dev-S5"
    posterior=archive/"h5"/(recording+".h5")
    reference=json.loads((archive/"score.json").read_bytes())["outputs"][recording]
    assert sha(posterior)==reference["h5_sha256"]
    with wave.open(str(audio)) as pcm:
        seconds=pcm.getnframes()/pcm.getframerate()
    with TemporaryDirectory() as temp:
        work=Path(temp)
        (work/(recording+".h5")).symlink_to(posterior)
        native=work/"native"
        subprocess.run([sys.executable,"-IB",str(root/"research_baseline/lseend_to_rttm.py"),str(work),str(native)],check=True)
        out=work/(recording+".rttm")
        usage=work/"time.txt"
        cmd=["python3","-Bm","research_baseline.inference","lseend",str(audio),str(out),"--max-speakers","5","--streaming"]
        subprocess.run(["/usr/bin/time","-o",str(usage),"-f","%e %M",*cmd],cwd=root,check=True)
        original=native/out.name
        expected=original.read_text().splitlines()
        actual=out.read_text().splitlines()
        runtime,peak=usage.read_text().split()
        data=dict(recording=recording,seconds=seconds,input_sha256=sha(audio),native_posterior_sha256=sha(posterior),
                  native_frames_per_head=reference["active_frames_per_head"],
                  native_rttm_sha256=sha(original),cli_rttm_sha256=sha(out),
                  byte_equal=actual==expected and sha(out)==sha(original),native_turns=len(expected),cli_turns=len(actual),
                  native_speakers=sorted({line.split()[7] for line in expected}),
                  cli_speakers=sorted({line.split()[7] for line in actual}),
                  native_only=len(set(expected)-set(actual)),cli_only=len(set(actual)-set(expected)),
                  elapsed_seconds=float(runtime),peak_rss_kib=int(peak),command=[*cmd[:5],"output.rttm",*cmd[6:]])
        assert len(data["native_speakers"])==5
        (here/"lseend-s5-cli.json").write_text(json.dumps(data,indent=1)+"\n")


if __name__=="__main__":
    verify()
