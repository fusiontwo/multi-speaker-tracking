"""Auxiliary LS-EEND control, file frontend, frame-streaming decoder."""

from pathlib import Path
import numpy as np
import torch
import hyperpyyaml
import subprocess
import time
import json
import hashlib
from streaming_infer_dia import (
    OnlineConformerRetentionDADiarization,
    extract_fbank,
    streaming_predict,
    build_streaming_cnn,
)

root = Path("../../baseline/.artifacts")
source = root / "src/lseend/LS-EEND"
config = (
    source / "conf/spk_onl_conformer_retention_enc_dec_nonautoreg_dihard3_infer.yaml"
)
weights = root / "models/lseend/dih3.ckpt"
cfg = hyperpyyaml.load_hyperpyyaml(config.read_text())
d = cfg["data"]
print(d)
model = OnlineConformerRetentionDADiarization(
    n_speakers=d["num_speakers"],
    in_size=(2 * d["context_recp"] + 1) * d["feat"]["n_mels"],
    **cfg["model"]["params"],
).eval()
assert (
    hashlib.sha256(weights.read_bytes()).hexdigest()
    == "da62f7e16f422f1c6518bd781e2e54c318b16881fc168f60a20db7870372818c"
)
raw = torch.load(weights, map_location="cpu", weights_only=False)
params = {
    k.removeprefix("model.").replace("dec.attractor_decoder.layers.", "dec.layers."): v
    for k, v in raw.items()
}
model.load_state_dict(params, strict=True)
cnn = build_streaming_cnn(model, "cpu")
wav = Path(".cache/nemo/ls.wav")
t0 = time.perf_counter()
subprocess.run(
    [
        "ffmpeg",
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-i",
        "../../../uma16-data-gen/data/N01_2026-11-25/episodes/A1/unzipped_16channel/A1-mic-01.wav",
        "-af",
        "aresample=8000:resampler=soxr",
        "-c:a",
        "pcm_s16le",
        str(wav),
    ],
    check=True,
)
feat = extract_fbank(
    str(wav),
    context_size=d["context_recp"],
    input_transform=d["feat_type"],
    frame_size=d["feat"]["win_length"],
    frame_shift=d["feat"]["hop_length"],
    subsampling=d["subsampling"],
)
t1 = time.perf_counter()
print("features", feat.shape, "wall", t1 - t0)
with torch.inference_mode():
    logits = streaming_predict(
        model, cnn, feat, d["max_speakers"] + 2, torch.device("cpu")
    )[:, 1:-1]
elapsed = time.perf_counter() - t1
assert torch.isfinite(logits).all() and logits.shape == (len(feat), 10)
np.savez(
    "results/raw/nemo_lseend.npz", p=logits.sigmoid().numpy(), logits=logits.numpy()
)
info = dict(
    params=sum(p.numel() for p in model.parameters()),
    seconds=elapsed,
    frontend=t1 - t0,
    rtf=(elapsed + t1 - t0) / 2727.0008125,
    weights_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
    labels=list(logits.size()),
)
Path("results/raw/nemo_lseend.json").write_text(json.dumps(info, indent=2) + "\n")
print(info)
