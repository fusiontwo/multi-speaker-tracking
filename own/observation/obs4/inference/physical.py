from inference import arrays
import numpy as np, subprocess, time, sys, torch, json, hashlib
from pathlib import Path
from models.phase import PhaseCoder


def pcm(row):
    pending = b""
    n = 0
    for f in row["paths"]:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(f),
            "-map",
            "0:a:0",
            "-f",
            "s32le",
            "-",
        ]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
            size = 48 * 3840 * 16 * 4
            while True:
                data = proc.stdout.read(size - len(pending))
                if not data:
                    break
                pending += data
                n += len(data)
                if len(pending) == size:
                    yield np.frombuffer(pending, "<i4").reshape(-1, 3840, 16).astype(
                        "f"
                    ) * np.float32(2**-31)
                    pending = b""
            assert proc.wait() == 0
    if pending:
        yield np.frombuffer(
            pending + bytes(-len(pending) % (3840 * 16 * 4)), "<i4"
        ).reshape(-1, 3840, 16).astype("f") * np.float32(2**-31)
    assert n == row["samples"] * 64


if __name__ == "__main__":
    arrays.start = time.time()
    arrays.stream = pcm
    model = PhaseCoder()
    for arg in sys.argv[1:]:
        night, episode = arg.split("/")
        folder = next(
            Path("../../../uma16-data-gen/data").glob(night + "_*/episodes/" + episode)
        )
        qc = json.loads((folder / "qc.json").read_text())
        assert qc["verdict"] == "pass"
        files = sorted(folder.glob("*.wv"))
        ident = night if night == "N11" else night + "_" + episode
        row = dict(id=ident, paths=list(map(str, files)), samples=qc["capture_frames"])
        row["sha"] = [hashlib.sha256(f.read_bytes()).hexdigest() for f in files]
        Path("data/manifests/" + ident + ".json").write_text(json.dumps(row, indent=2))
        arrays.extract(row, model)
