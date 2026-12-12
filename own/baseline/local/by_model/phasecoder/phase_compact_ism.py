"""Generate B512 shards with the same scalar-wall PRA model and deterministic seeds."""
import ctypes
import functools
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyroomacoustics as pra
from pyroomacoustics.utilities import design_highpass_filter_sos
from scipy.signal import sosfiltfilt

from phase_pipeline_stream import room


@functools.cache
def kernel():
    lib = ctypes.CDLL(os.environ["PHASE_SHOEBOX_LIB"])
    vector = np.ctypeslib.ndpointer
    f32 = vector(dtype=np.float32, ndim=1, flags="C_CONTIGUOUS")
    f64 = vector(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    i = ctypes.c_int
    lib.shoebox.argtypes = [f32, f32, f64, f32, i, i, ctypes.c_double, i, i, f32, i]
    lib.shoebox.restype = i
    return lib.shoebox


class OmniShoebox(pra.ShoeBox):
    """Specialized for the single-source, flat-material rooms in R.make_room."""
    def __init__(self, dims, *, fs, materials, max_order):
        super().__init__(dims, fs=fs, materials=materials, max_order=max_order)
        self.absorption = np.array([materials[name].absorption_coeffs[0]
                                    for name in self.wall_names], dtype="f4")
        if not pra.Material.all_flat(materials):
            raise ValueError("Expected flat wall absorption")

    def compute_rir(self):
        src, = self.sources
        source = np.ascontiguousarray(src.position, dtype="f4")
        taps = pra.constants.get("frac_delay_length")
        gran = pra.constants.get("sinc_lut_granularity")
        # Triangle inequality bounds all paths in the L1 reflection lattice.
        distance_bound = self.max_order * max(self.shoebox_dim) + 2*np.linalg.norm(self.shoebox_dim)
        capacity = int(np.ceil(distance_bound / self.c * self.fs)) + taps + 8
        sos = (design_highpass_filter_sos(self.fs, pra.constants.get("rir_hpf_fc"),
                                           **pra.constants.get("rir_hpf_kwargs"))
               if pra.constants.get("rir_hpf_enable") else None)
        self.rir = []
        for mic in self.mic_array.R.T:
            h = np.zeros(capacity, "f4")
            n = kernel()(self.shoebox_dim, source, np.ascontiguousarray(mic, dtype="f8"),
                         self.absorption, self.max_order, self.fs, self.c, taps, gran, h, capacity)
            if not 0 < n <= capacity:
                raise ValueError("Image-source delay outside allocated impulse response")
            self.rir.append([h[:n] if sos is None else sosfiltfilt(sos, h[:n])])


def fast_room(room_id):
    # This worker runs one job at a time in its own process. The upstream sampler,
    # materials, truncation, T20 fit and fallback all execute without modification.
    with patch.object(pra, "ShoeBox", OmniShoebox):
        return room(room_id)
