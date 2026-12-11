"""Batched CPU Silero VAD on individual 250 ms analysis windows, with state confined to each window."""

import struct
import sys
from pathlib import Path
import numpy as np


def read_n(stream, n):
    data = stream.read(n)
    if len(data) != n:
        raise EOFError("Incomplete VAD request")
    return data


def worker(path):
    import onnxruntime as ort

    opt = ort.SessionOptions()
    opt.inter_op_num_threads = opt.intra_op_num_threads = 1
    model = ort.InferenceSession(str(path), sess_options=opt, providers=["CPUExecutionProvider"])
    src = sys.stdin.buffer
    dst = sys.stdout.buffer
    for h in iter(lambda: src.read(4), b""):
        n = struct.unpack("<I", h)[0]
        wav = np.frombuffer(read_n(src, n * 4000 * 4), dtype="<f4").reshape(n, 4000)
        padded = np.pad(wav, ((0, 0), (64, 96)))
        state = np.zeros((2, n, 128), "f4")
        out = []
        for i in range(8):
            clip = np.ascontiguousarray(padded[:, 512 * i : 512 * i + 576])
            value, state = model.run(None, dict(input=clip, state=state, sr=np.array(16000, dtype="i8")))
            out.append(value[:, 0])
        dst.write(np.stack(out, axis=1).astype("<f4").tobytes())
        dst.flush()


if __name__ == "__main__":
    worker(Path(sys.argv[1]))
