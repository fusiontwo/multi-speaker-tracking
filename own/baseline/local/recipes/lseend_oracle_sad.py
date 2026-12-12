"""Apply the paper's additional oracle-SAD condition to a fresh full raw LS-EEND run."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import sys

import h5py
import hyperpyyaml
import numpy as np

base = Path(__file__).resolve().parents[1]
root = (base / ".artifacts").resolve()
source = root / "src/lseend/LS-EEND"
sys.path.insert(0, str(source))
from metrics import DiarizationErrorRate, gen_ref
from sad_post_process import sad_post_proposs

parser = argparse.ArgumentParser()
parser.add_argument("raw_run", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--expected", type=int, required=True, choices=[1, 16, 18])
args = parser.parse_args()
raw_run = args.raw_run.resolve(strict=True)
args.output.mkdir(parents=True, exist_ok=False)
for name in ("segments", "utt2spk", "reco2dur"):
    shutil.copyfile(raw_run/name, args.output/name)
lines = []
inputs = []
native = {}
corpus = "ami"
if (raw_run/"configuration.json").is_file() and (raw_run/"recordings.json").is_file():
    config = json.loads((raw_run/"configuration.json").read_text())
    split = config["split"]
    if split == "dihard3-sample":
        corpus = "dihard3"
        dataset = root/"data/diarization-benchmarks/dihard3-sample"
        sources = {r["uid"]:r for r in json.loads((dataset/"manifest.json").read_text())}
        assert set(sources) == {"DH_EVAL_0002"}
    else:
        assert split in ("dev","test")
        dataset = root/"data"/("ami-dev" if split=="dev" else "ami")
        sources = {r["session"]:r for r in json.loads((dataset/"manifest.json").read_text()) if r["channel"]=="ihm"}
    native = {r["uid"]:r for r in json.loads((raw_run/"recordings.json").read_text())}
    assert len(native)==args.expected
for row in (raw_run/"wav.scp").read_text().splitlines():
    uid, original = row.split(maxsplit=1)
    audio = Path(original)
    item = dict(uid=uid, posterior_sha256=hashlib.sha256((raw_run/(uid+".h5")).read_bytes()).hexdigest())
    if native:
        raw = dataset/sources[uid]["file"]
        source_hash = hashlib.sha256(raw.read_bytes()).hexdigest()
        assert source_hash==sources[uid]["sha256"]==native[uid]["raw_sha256"]
        assert item["posterior_sha256"]==native[uid]["h5_sha256"]
        # The Lightning run's temporary Kaldi WAV has expired. Rebuild the label
        # reader's input from the original meeting with the same resampling filter.
        command = ["ffmpeg","-nostdin","-v","error","-i",str(raw),"-af","aresample=8000:resampler=soxr",
                   "-c:a","pcm_s16le","-f","wav","pipe:1"]
        rx = shlex.join(command)+" |"
        item.update(raw_sha256=source_hash, inference_wav_sha256=native[uid]["pcm_8k_wav_sha256"])
    elif audio.is_file():
        rx = str(audio)
    else:
        zst = audio.with_suffix(".wav.zst")
        receipt = json.loads(audio.with_suffix(".wav.sha256.json").read_text())
        assert hashlib.sha256(zst.read_bytes()).hexdigest() == receipt["compressed_sha256"]
        rx = f"zstd -dqc -- {shlex.quote(str(zst))} |"
    lines.append(f"{uid} {rx}\n")
    inputs.append(item)
assert len(inputs) == len({x["uid"] for x in inputs}) == args.expected
(args.output/"wav.scp").write_text("".join(lines))
with (source/f"conf/spk_onl_conformer_retention_enc_dec_nonautoreg_{corpus}_infer.yaml").open() as f:
    cfg = hyperpyyaml.load_hyperpyyaml(f)
cfg["data"]["val_data_dir"] = str(args.output.resolve())
sad_post_proposs(cfg, str(raw_run), str(args.output), threshold=0.5, median=1)
metric = DiarizationErrorRate(collar=0, skip_overlap=False)
gen_ref(cfg, str(args.output), metric, threshold=0.5, median=1)
for item in inputs:
    file = args.output / (item["uid"]+".h5")
    with h5py.File(file) as changed, h5py.File(raw_run/file.name) as original:
        decision = np.array(changed["T_hat"])
        assert decision.shape == original["T_hat"].shape and np.isin(decision, [0, 1]).all()
    item["output_sha256"] = hashlib.sha256(file.read_bytes()).hexdigest()
score = dict(recordings=len(inputs),raw_run=str(raw_run),python=sys.executable,
             DER_percent=100*float(abs(metric)),components={k:float(v) for k,v in metric.accumulated_.items()},
             inputs=inputs)
pending = args.output/"score.pending"
pending.write_text(json.dumps(score,indent=2)+"\n")
pending.replace(args.output/"score.json")
