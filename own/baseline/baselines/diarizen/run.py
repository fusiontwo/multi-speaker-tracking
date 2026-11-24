from contextlib import nullcontext
from unittest.mock import patch

import random
import numpy as np
import torch

from . import audio_compat  # noqa: F401 - install soundfile compatibility before importing pyannote
from diarizen.pipelines.inference import DiariZenPipeline
from common.diarization_runner import annotation_segments, run


def load(args):
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    if args.embedding is None:
        raise ValueError("The official local embedding file is required")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    # Upstream selects the device during construction and exposes no device argument.
    selection = patch.object(torch.cuda, "is_available", return_value=False) if args.device == "cpu" else nullcontext()
    with selection:
        pipeline = DiariZenPipeline(args.weights, str(args.embedding))
    if pipeline.device.type != args.device or pipeline._segmentation.device.type != args.device:
        raise ValueError("Upstream selected a different inference device")
    if args.feature_norm_rows is not None:
        from .feature_norm import install_feature_norm
        install_feature_norm(pipeline._segmentation.model, args.feature_norm_rows)
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise ValueError("Batch size must be positive")
        pipeline._segmentation.batch_size = args.batch_size
        pipeline.embedding_batch_size = args.batch_size
    args.inference_settings = dict(
        segmentation_batch_size=pipeline._segmentation.batch_size,
        embedding_batch_size=pipeline.embedding_batch_size,
        batch_size_source="release" if args.batch_size is None else "command_line",
    )
    if args.seed is not None:
        args.inference_settings.update(seed=args.seed, device=args.device, torch=str(torch.__version__))
    if args.feature_norm_rows is not None:
        args.inference_settings["first_feature_norm_rows"] = args.feature_norm_rows
        from common.file_hash import sha256_file
        from pathlib import Path
        args.inference_settings["feature_norm_sha256"] = sha256_file(Path(__file__).with_name("feature_norm.py"))
    return lambda path: annotation_segments(pipeline(str(path), sess_name=path.stem))


def configure(parser):
    parser.add_argument("--seed",type=int,help="Fix Python, NumPy and PyTorch seeds before loading the model")
    parser.add_argument("--batch-size", type=int, help="Override both batch sizes from the released model config")
    parser.add_argument("--feature-norm-rows", type=int, help="Limit scratch space for the first per-frame channel normalization")


if __name__ == "__main__":
    run(load, configure)
