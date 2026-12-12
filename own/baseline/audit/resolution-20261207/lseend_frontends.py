"""Cross the two released LS-EEND frontends and decoders on unmodified AMI WAVs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import subprocess
import sys

here = Path(__file__).resolve().parent
root = here.parents[1]
base = root / ".artifacts/outputs/lseend-paperfaithful-20261202/A"
out = here / "lseend-frontends"


def digest(path):
    with path.open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1048576), b""):
            result.update(block)
    return result.hexdigest()


def main():
    out.mkdir(exist_ok=True)
    summary = {}
    for uid in ("TS3004b", "IB4001"):
        audio = base / "data-dev" / (uid + ".wav")
        archive = base / "run-dev-S5"
        posterior = archive / "h5" / (uid + ".h5")
        row = json.loads((archive / "score.json").read_bytes())["outputs"][uid]
        assert digest(posterior) == row["h5_sha256"]
        with TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / posterior.name).symlink_to(posterior)
            subprocess.run([sys.executable, "-IB", str(root / "research_baseline/lseend_to_rttm.py"),
                            str(work), str(work / "ref")], check=True)
            native = work / "ref" / (uid + ".rttm")
            reference = set(native.read_text().splitlines())
            for front in ("wav", "kaldi-file"):
                for decoder in ("streaming", "batch"):
                    key = "-".join((uid, front, decoder))
                    receipt = out / (key + ".json")
                    if not receipt.exists():
                        hyp = work / (key + ".rttm")
                        cmd = ["python3", "-Bm", "research_baseline.inference", "lseend", str(audio),
                               str(hyp), "--max-speakers", "5", "--frontend", front]
                        if decoder == "streaming":
                            cmd.append("--streaming")
                        usage = work / "time"
                        subprocess.run(["/usr/bin/time", "-f", "%e %M", "-o", str(usage), *cmd], cwd=root, check=True)
                        got = set(hyp.read_text().splitlines())
                        seconds, rss = usage.read_text().split()
                        data = dict(recording=uid, frontend=front, decoder=decoder,
                                    input_sha256=digest(audio), native_posterior_sha256=row["h5_sha256"],
                                    native_rttm_sha256=digest(native), cli_rttm_sha256=digest(hyp),
                                    byte_equal=native.read_bytes()==hyp.read_bytes(), native_turns=len(reference),
                                    cli_turns=len(got), native_only=sorted(reference-got), cli_only=sorted(got-reference),
                                    seconds=float(seconds), peak_rss_kib=int(rss), command=[*cmd[:5],"output.rttm",*cmd[6:]])
                        if uid=="TS3004b" and front=="wav" and decoder=="streaming":
                            assert data["cli_rttm_sha256"]==json.loads((here/"lseend-s5-cli.json").read_bytes())["cli_rttm_sha256"]
                        pending=receipt.with_suffix(".pending")
                        pending.write_text(json.dumps(data,indent=1)+"\n")
                        pending.replace(receipt)
                    summary[key] = json.loads(receipt.read_bytes())["byte_equal"]
    (out/"complete.json").write_text(json.dumps(summary,indent=1)+"\n")


if __name__=="__main__":
    main()
