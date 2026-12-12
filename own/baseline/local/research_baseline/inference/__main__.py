"""Dispatch one research recording to its local model environment."""
import os
import sys

from . import run

if sys.argv[1:2] in (["dicow"], ["dixtral"]) and not any(
        arg.split("=", 1)[0] == "--activity-rttm" for arg in sys.argv[2:]):
    from . import cutset

    sys.exit(cutset.main(sys.argv[1:]))

args = run.arguments()
python = run.ART / "env" / run.ENVIRONMENTS[args.model] / "bin/python"
if not python.is_file():
    sys.exit(f"Missing local model interpreter: {python}")
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", HF_HUB_OFFLINE="1",
           TRANSFORMERS_OFFLINE="1", HF_HUB_CACHE=str(run.ART / "hub"),
           PYANNOTE_METRICS_ENABLED="0", HF_HUB_DISABLE_TELEMETRY="1",
           GRADIO_ANALYTICS_ENABLED="False",
           OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
env.pop("PYTHONPATH", None)
os.execve(python, [str(python), "-I", "-B", run.__file__, *sys.argv[1:]], env)
