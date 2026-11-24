"""Pinned NVIDIA checkpoint, model-card Transformers inference and postprocessing."""

import soundfile as sf
import torch
from transformers import AutoModelForAudioFrameClassification, AutoProcessor
from common.diarization_runner import run


def chunks(processor, audio):
    first_samples = processor.num_samples_first_audio_chunk
    yield processor(
        audio[:first_samples],
        sampling_rate=16000,
        is_streaming=True,
        is_first_audio_chunk=True,
        is_last_audio_chunk=len(audio) <= first_samples,
    )
    if len(audio) <= first_samples:
        return
    cursor = processor.num_mel_frames_per_step
    while True:
        start = processor.audio_chunk_start(cursor)
        end = start + processor.num_samples_per_audio_chunk
        last = end >= len(audio)
        yield processor(
            audio[start:end],
            sampling_rate=16000,
            is_streaming=True,
            is_first_audio_chunk=False,
            is_last_audio_chunk=last,
        )
        if last:
            return
        cursor += processor.num_mel_frames_per_step


def load(args):
    processor = AutoProcessor.from_pretrained(args.weights, local_files_only=True)
    model = (
        AutoModelForAudioFrameClassification.from_pretrained(
            args.weights, local_files_only=True
        )
        .to(args.device)
        .eval()
    )
    if args.mode != "offline":
        processor.set_streaming_mode(args.mode)

    def predict(path):
        audio, rate = sf.read(path, dtype="float32")
        if args.mode == "offline":
            inputs = processor(audio, sampling_rate=rate).to(
                model.device, dtype=model.dtype
            )
            outputs = model(**inputs)
            rows = processor.extract_speaker_dict(
                outputs.logits, inputs.attention_mask
            )[0]
        else:
            cache = None
            logits = []
            for inputs in chunks(processor, audio):
                inputs = inputs.to(model.device, dtype=model.dtype)
                outputs = model(**inputs, speaker_cache=cache)
                cache = outputs.speaker_cache
                logits.append(outputs.logits)
            rows = processor.extract_speaker_dict(torch.cat(logits, dim=1))[0]
        return [
            dict(
                start=float(s["Start"]), end=float(s["End"]), speaker=str(s["Speaker"])
            )
            for s in rows
        ]

    return predict


def configure(parser):
    parser.add_argument(
        "--mode",
        choices=["offline", "low_latency", "very_low_latency", "ultra_low_latency"],
        default="offline",
    )


if __name__ == "__main__":
    run(load, configure)
