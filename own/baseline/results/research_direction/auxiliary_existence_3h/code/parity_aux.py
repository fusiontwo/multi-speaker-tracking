"""Numerically validate cropped four-stream stitching and frozen SpatialNet's original streaming path, without reference audio."""

from pathlib import Path
import json
import subprocess
import soundfile as sf
import torch
import numpy as np
from auxlib import BASE, FS, OUT, PREV, read, save
from model_pairs import load_models, crop_mc
from baselines.mca_dcf_ds.continuous_mc import separate
from experiments import notsofar_precursor as precursor


class Prefix:
    def __init__(self, x):
        self.x = x
        self.index = 0

    def __len__(self):
        return len(self.x)

    def seek(self, offset):
        self.index = offset

    def read(self, size, dtype):
        return self.x[self.index : self.index + size].astype(dtype)


def main():
    torch.set_num_threads(2)
    s, mc, nsd, bank, stft = load_models()
    recs = read(OUT / "recordings.json")
    sid = next(k for k in sorted(recs) if recs[k]["dataset"] == "libricss")
    row = recs[sid]
    frames = 32 * FS
    x, _ = sf.read(row["raw"][0], frames=frames, dtype="float32")
    prob = precursor.infer(Path(row["native_front"]), nsd, bank)[0]["probabilities"][:, : frames // 160]
    cfg = dict(
        window_samples=204800,
        hop_samples=102400,
        local_slots=4,
        device="cuda",
        stft_frame=1024,
        stft_step=256,
    )
    y, _, native_error = separate(x, prob, mc, stft, cfg)
    blocks = np.array([0, 7, 18, 31])
    pieces, ids, nw, recon = crop_mc(Prefix(x), blocks, prob, mc, stft)
    error = 0.0
    for j, b in enumerate(blocks):
        yy = y[:, b * FS : (b + 1) * FS]
        order = np.argsort(-np.mean(yy**2, axis=1), kind="stable")[:2]
        assert np.array_equal(ids[j], order)
        error = max(error, float(abs(yy[order] - pieces[j]).max()))
    assert error <= 1e-6
    sid2 = next(k for k in sorted(recs) if recs[k]["dataset"] == "notsofar")
    files = recs[sid2]["raw"]
    b = 12
    with torch.inference_mode():
        x = np.stack([sf.read(p, start=(b - 3) * FS, frames=4 * FS, dtype="float32")[0] for p in files])
        local = s(torch.from_numpy(x).cuda()[None])[0, :, -FS:].cpu().numpy()
    proc = subprocess.Popen(
        [str(BASE / ".venv-gpu/bin/python"), str(PREV / "code/gpu_stream.py")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    try:
        assert proc.stdout.readline() == b"READY\n"
        proc.stdin.write((json.dumps(dict(files=files, block=b)) + "\n").encode())
        proc.stdin.flush()
        reply = np.frombuffer(proc.stdout.read(2 * FS * 4), dtype="<f4").reshape(2, FS)
    finally:
        proc.stdin.close()
        assert proc.wait() == 0
    err = float(abs(local - reply).max())
    assert err < 1e-6
    save(
        OUT / "model_parity.json",
        dict(
            MCA=dict(
                session=sid,
                blocks=blocks.tolist(),
                max_output_abs=error,
                same_slot_order=True,
                original_raw_roundtrip=native_error,
                cropped_raw_roundtrip=recon,
                windows=nw,
            ),
            SpatialNet=dict(session=sid2, block=b, max_output_abs=err),
        ),
    )


if __name__ == "__main__":
    main()
