"""Run the geometry binding tests with the locked PhaseCoder interpreter."""
import os
from pathlib import Path
import subprocess
import unittest


class PhaseCoderEnvironmentTest(unittest.TestCase):
    def test_patch_geometry_and_relative_phase(self):
        root = Path(__file__).resolve().parents[1]
        python = root / ".artifacts/env/phasecoder-gpu/bin/python"
        script = root / "audit/completion-20261203/phasecoder/geometry_regression.py"
        subprocess.run([python, "-IB", script], check=True, cwd=root,
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu",
                                OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))


if __name__ == "__main__":
    unittest.main()
