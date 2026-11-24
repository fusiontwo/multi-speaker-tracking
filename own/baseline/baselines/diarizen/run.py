from . import audio_compat  # noqa: F401 - install soundfile compatibility before importing pyannote
from diarizen.pipelines.inference import DiariZenPipeline
from common.diarization_runner import annotation_segments, run


def load(args):
    if args.embedding is None or args.device != "cuda":
        raise ValueError(
            "This replay requires the official local embedding file and CUDA"
        )
    pipeline = DiariZenPipeline(args.weights, str(args.embedding))
    pipeline._segmentation.batch_size = 4
    pipeline.embedding_batch_size = 4
    return lambda path: annotation_segments(pipeline(str(path), sess_name=path.stem))


if __name__ == "__main__":
    run(load)
