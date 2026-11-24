from . import audio_compat  # noqa: F401 - install soundfile compatibility before importing pyannote
from diarizen.pipelines.inference import DiariZenPipeline
from common.diarization_runner import annotation_segments, run


def load(args):
    if args.embedding is None or args.device != "cuda":
        raise ValueError(
            "This replay requires the official local embedding file and CUDA"
        )
    pipeline = DiariZenPipeline(args.weights, str(args.embedding))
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
    return lambda path: annotation_segments(pipeline(str(path), sess_name=path.stem))


def configure(parser):
    parser.add_argument("--batch-size", type=int, help="Override both batch sizes from the released model config")


if __name__ == "__main__":
    run(load, configure)
