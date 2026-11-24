"""Greedy whole-meeting MOSS inference on the verified eight-channel AISHELL-4 test split."""

import argparse
import hashlib
import json
import os
import resource
import time
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch

from baselines.moss_transcribe_diarize.run import ROOT, Transcriber, parse_transcript
from evaluation.rebuild.predictive_evidence import bundle


def read_wave(path, receipt, channel):
    if channel not in {"first", "mean"}:
        raise ValueError(channel)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != receipt[path.name]["sha256"]:
            raise ValueError(f"Input checksum mismatch: {path}")
    with sf.SoundFile(path) as sound:
        if sound.samplerate != 16000 or sound.channels != 8:
            raise ValueError(path)
        mono = np.empty(sound.frames, dtype=np.float32)
        offset = 0
        for block in sound.blocks(blocksize=65536, dtype="float32"):
            end = offset + len(block)
            if channel == "mean":
                np.mean(block, axis=1, out=mono[offset:end])
            else:
                mono[offset:end] = block[:, 0]
            offset = end
        if offset != len(mono):
            raise ValueError(f"Incomplete audio read: {path}")
        return mono


def save(row, dest, path):
    temp = dest / (path.stem + ".partial")
    temp.write_text(json.dumps(row, ensure_ascii=False))
    os.replace(temp, dest / (path.stem + ".json"))
    print(path.stem, row["generated_tokens"], round(row["seconds"], 1), flush=True)


def validate_saved(path, receipt, channel, author_inference, audio_chunk_batch=None):
    row = json.loads(path.read_text())
    source = receipt.get(path.with_suffix(".flac").name)
    expected_channel = 0 if channel == "first" else "mean_of_8"
    if (
        source is None
        or row.get("session") != path.stem
        or row.get("source_sha256") != source["sha256"]
        or row.get("input_seconds") != source["frames"] / source["samplerate"]
        or row.get("channel") != expected_channel
        or author_inference != ("inference_route" in row)
        or row.get("audio_chunk_batch") != audio_chunk_batch
        or row.get("token_cap") != 65536
        or not isinstance(row.get("segments"), list)
        or not isinstance(row.get("text"), str)
    ):
        raise ValueError(f"Saved prediction does not match this run: {path}")


def run_author(model, path, dest, receipt, channel, audio_chunk_batch=None):
    wave = read_wave(path, receipt, channel)
    pcm_hash = hashlib.sha256(wave).hexdigest()
    seconds = len(wave) / 16000
    with TemporaryDirectory() as tmp:
        mono = Path(tmp) / "array.wav"
        sf.write(mono, wave, 16000, subtype="FLOAT")
        del wave
        row = model.transcribe(mono, limit=65536)
    row.update(
        session=path.stem,
        source_sha256=receipt[path.name]["sha256"],
        channel=0 if channel == "first" else "mean_of_8",
        input_pcm_f32_sha256=pcm_hash,
        input_seconds=seconds,
        inference_route="author generate_transcription, BF16 autocast during prepare_inputs",
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if audio_chunk_batch is not None:
        row["audio_chunk_batch"] = audio_chunk_batch
    save(row, dest, path)


@torch.inference_mode()
def run(model, paths, dest, receipt, limit, channel="first"):
    waves = [read_wave(path, receipt, channel) for path in paths]
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    batch = bundle(model, waves)
    # The released processor right-pads. Decoder-only generation on unequal
    # lengths requires left padding so the last prompt position is valid.
    for ids, mask in zip(batch.input_ids, batch.attention_mask):
        pad = int((mask == 0).sum())
        if pad:
            ids.copy_(ids.roll(pad))
            mask.copy_(mask.roll(pad))
    with torch.autocast("cuda", dtype=model.dtype):
        generated = model.model.generate(**batch, max_new_tokens=limit, do_sample=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    tok = model.processor.tokenizer
    end_ids = model.model.generation_config.eos_token_id
    if isinstance(end_ids, int):
        end_ids = [end_ids]
    for i, path in enumerate(paths):
        ids = generated[i, batch.input_ids.shape[1] :].tolist()
        end = next((j + 1 for j, k in enumerate(ids) if k in end_ids), len(ids))
        text = tok.decode(ids[:end], skip_special_tokens=True).strip()
        row = {
            "session": path.stem,
            "source_sha256": receipt[path.name]["sha256"],
            "channel": 0 if channel == "first" else "mean_of_8",
            "input_pcm_f32_sha256": hashlib.sha256(waves[i]).hexdigest(),
            "input_seconds": len(waves[i]) / 16000,
            "text": text,
            "prompt_len": int(batch.attention_mask[i].sum()),
            "generated_tokens": end,
            "segments": [asdict(s) for s in parse_transcript(text)],
            "seconds": elapsed,
            "timing_scope": "wall time for the entire batch",
            "batch": [f.stem for f in paths],
            "token_cap": limit,
            "reached_eos": bool(end and ids[end - 1] in end_ids),
            "cuda_bytes": torch.cuda.max_memory_allocated(),
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
        save(row, dest, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--session", help="Repeat one named meeting from the verified test split"
    )
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--audio-chunk-batch", type=int,
        help="Limit simultaneous independent Whisper chunks without changing the complete recording given to the decoder")
    parser.add_argument("--channel", choices=["first", "mean"], default="first")
    parser.add_argument(
        "--author-inference",
        action="store_true",
        help="Use the released file loader, feature precision and generation helper per meeting",
    )
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "checkpoints/moss_transcribe_diarize"
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.audio_chunk_batch is not None and (args.audio_chunk_batch < 1 or not args.author_inference):
        parser.error("Chunk batching requires author inference and a positive batch size")
    args.output.mkdir(exist_ok=True, parents=True)
    receipt = {
        Path(r["file"]).name: r
        for r in json.loads((args.corpus / "receipt.json").read_text())["files"]
        if r["file"].endswith(".flac")
    }
    paths = sorted(
        (args.corpus / "test/wav").glob("*.flac"),
        key=lambda p: receipt[p.name]["frames"],
    )
    if len(paths) != 20:
        raise ValueError("Incomplete test split")
    if args.session:
        paths = [path for path in paths if path.stem == args.session]
        if len(paths) != 1:
            parser.error("Session is absent from the released test split")
    for path in args.output.glob("*.json"):
        validate_saved(path, receipt, args.channel, args.author_inference, args.audio_chunk_batch)
    todo = [p for p in paths if not (args.output / (p.stem + ".json")).exists()]
    if not todo:
        return
    model = Transcriber(args.weights)
    if args.audio_chunk_batch is not None:
        from baselines.moss_transcribe_diarize.bounded_audio import bound_audio_batches
        bound_audio_batches(model.processor, model.model, args.audio_chunk_batch)
    if args.author_inference:
        for path in todo:
            run_author(model, path, args.output, receipt, args.channel, args.audio_chunk_batch)
        return
    size = args.batch_size
    while todo:
        pack = todo[:size]
        try:
            run(model, pack, args.output, receipt, 65536, args.channel)
        except torch.OutOfMemoryError:
            if size == 1:
                raise
        else:
            del todo[: len(pack)]
            continue
        torch.cuda.empty_cache()
        size = max(1, size // 2)
        print("Retrying with batch size", size, flush=True)


if __name__ == "__main__":
    main()
