"""Compare native and microbatched MOSS inputs, audio embeddings and generation on identical speech."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import soundfile as sf
import torch

from baselines.moss_transcribe_diarize.bounded_audio import bound_audio_batches
from baselines.moss_transcribe_diarize.run import ROOT, Transcriber, build_transcription_messages
from common.file_hash import sha256_file
from evaluation.rebuild.aishell_long import read_wave
from moss_transcribe_diarize.inference_utils import prepare_inputs


def tensor_sha(t):
    return hashlib.sha256(t.contiguous().view(torch.uint8).numpy()).hexdigest()


def capture(transcriber, audio):
    with torch.inference_mode(), torch.autocast("cuda", dtype=transcriber.dtype):
        inputs = prepare_inputs(transcriber.processor, build_transcription_messages(audio),
                                device=transcriber.device).to(transcriber.device)
        embeds, = transcriber.model.get_audio_features(inputs.input_features, inputs.audio_feature_lengths,
                                                       inputs.audio_chunk_mapping)
        matrices = {k:v.cpu() for k,v in inputs.items()}
        matrices["audio_embeddings"] = embeds.cpu()
    return matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = Path("data_external/aishell4")
    records = {Path(r["file"]).name:r for r in json.loads((root/"receipt.json").read_text())["files"]}
    src = min((root/"test/wav").glob("*.flac"), key=lambda p: records[p.name]["frames"])
    model = Transcriber(ROOT/"checkpoints/moss_transcribe_diarize")
    with tempfile.TemporaryDirectory() as temp:
        wav = Path(temp)/"audio.wav"
        samples = 16000*65
        sf.write(wav, read_wave(src, records, "mean")[:samples], 16000, subtype="FLOAT")
        before = capture(model, wav)
        first = model.transcribe(wav, limit=256)
        bound_audio_batches(model.processor, model.model, 2)
        after = capture(model, wav)
        second = model.transcribe(wav, limit=256)
    if before.keys() != after.keys() or len(before["audio_feature_lengths"]) != 3:
        raise ValueError("Expected the identical three native Whisper chunks")
    stats = {}
    for key, old in before.items():
        new = after[key]
        if new.shape != old.shape or new.dtype != old.dtype:
            raise ValueError(f"Different tensor format for {key}")
        error = (old.float()-new.float()).abs()
        stats[key] = dict(shape=list(old.shape), changed=int(torch.count_nonzero(error)), max_abs=float(error.max()),
                          native_sha256=tensor_sha(old), bounded_sha256=tensor_sha(new))
    result = dict(source_sha256=sha256_file(src), source=src.name, start_sample=0, samples=samples, batch=2,
                  tensors=stats, native=first, bounded=second, same_text=first["text"] == second["text"],
                  scope="65 seconds of the shortest original test WAV. Whole-meeting behavior requires separate evaluation.")
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
