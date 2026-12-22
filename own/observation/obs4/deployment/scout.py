"""ctypes driver for C numerical checks. No reference labels used."""

from pathlib import Path
import ctypes as c
import numpy as np


class Result(c.Structure):
    _fields_ = [
        ("score", c.c_float * 4),
        ("mic", c.c_uint8 * 4),
        ("winner", c.c_uint8),
        ("candidates", c.c_uint8),
    ]


native = c.CDLL(str(Path(__file__).with_name("libscout.so").resolve()))
native.scout_init.argtypes = [c.c_void_p, c.c_int]
native.scout_block.argtypes = [
    c.c_void_p,
    c.c_int,
    c.c_void_p,
    c.c_size_t,
    c.c_int,
    c.POINTER(Result),
]
native.scout_push10.argtypes = [
    c.c_void_p,
    c.c_void_p,
    c.c_int,
    c.c_void_p,
    c.POINTER(c.c_uint),
    c.POINTER(Result),
]
native.scout_bank_bytes.restype = c.c_size_t
native.scout_result_bytes.restype = c.c_size_t
assert native.scout_result_bytes() == c.sizeof(Result)


def quantize(x, fmt):
    if fmt == 0:
        return np.ascontiguousarray(x, dtype="f")
    scale = 32768 if fmt == 1 else 128
    return np.ascontiguousarray(
        np.clip(np.rint(x * scale), -scale, scale - 1),
        dtype=np.int16 if fmt == 1 else np.int8,
    )


class Scout:
    def __init__(self, fmt=0):
        self.bank = (c.c_float * (native.scout_bank_bytes() // 4))()
        self.fmt = fmt
        if native.scout_init(self.bank, fmt):
            raise ValueError("unsupported precision")

    def run(self, x):
        a = quantize(x, self.fmt)
        if a.ndim != 3 or a.shape[1] != 3840 or a.shape[2] not in (7, 8, 16):
            raise ValueError("expected [B,3840,M] with M=7,8,16")
        out = Result()
        scores = []
        selected = []
        for block in a:
            if (
                native.scout_block(
                    self.bank,
                    self.fmt,
                    block.ctypes.data,
                    3840,
                    a.shape[-1],
                    c.byref(out),
                )
                != 0
            ):
                raise ValueError("invalid block")
            scores.append(list(out.score)[: out.candidates])
            selected.append(list(out.mic))
        return np.array(selected), np.array(scores)

    def features(self, x, scale=False):
        """Output [B,2,9] in models.scout.scout order for 7/8/16 channels."""
        x = np.ascontiguousarray(x, dtype="f")
        if x.ndim != 3 or x.shape[1] != 3840 or x.shape[2] not in (7, 8, 16):
            raise ValueError("expected [B,3840,M] with M=7,8,16")
        m = x.shape[-1]
        result = np.empty((len(x), 2, 9), "f")
        if scale:
            if self.fmt == 0:
                raise ValueError("block scaling requires integer PCM")
            buf = np.empty((3840, m), dtype=np.int16 if self.fmt == 1 else np.int8)
        else:
            x = quantize(x, self.fmt)
        for i, b in enumerate(x):
            exp = 0
            if scale:
                exp = native.scout_scale(b.ctypes.data, buf.ctypes.data, m, self.fmt)
                if exp < 0:
                    raise ValueError("invalid PCM for quantization")
                b = buf
            if (
                native.scout_features(
                    self.bank,
                    self.fmt,
                    b.ctypes.data,
                    3840,
                    m,
                    exp,
                    result[i].ctypes.data,
                )
                != 0
            ):
                raise ValueError("invalid scout inputs")
        return result


native.scout_scale.argtypes = [c.c_void_p, c.c_void_p, c.c_int, c.c_int]
native.scout_features.argtypes = [
    c.c_void_p,
    c.c_int,
    c.c_void_p,
    c.c_size_t,
    c.c_int,
    c.c_int,
    c.c_void_p,
]
