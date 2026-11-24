"""English target-speaker ASR with the released DiCoW v3.3 decoder."""

import argparse
import importlib
import json
import math
import re
import sys
import time
import types
from contextlib import nullcontext
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoFeatureExtractor, AutoTokenizer


def speaker_activity(intervals, speakers, frames, samples, fractional):
    """Accumulate the occupied samples in each 20 ms frame without a sample-rate mask."""
    activity = torch.zeros((len(speakers), frames))
    for index, speaker in enumerate(speakers):
        windows = sorted(
            (r["start"], r["end"]) for r in intervals if str(r["speaker"]) == speaker
        )
        if not fractional:
            for start, end in windows:
                activity[
                    index, max(0, round(start * 50)) : min(frames, round(end * 50))
                ] = 1
            continue
        # Lhotse rounds nonnegative times to samples with ROUND_HALF_UP.
        last = 0
        for start, end in windows:
            lo = max(last, math.floor(round(start * 16000, 8) + 0.5))
            hi = min(samples, math.floor(round(end * 16000, 8) + 0.5))
            if lo >= hi:
                continue
            last = hi
            first, final = lo // 320, (hi - 1) // 320
            if first == final:
                activity[index, first] += hi - lo
            else:
                activity[index, first] += (first + 1) * 320 - lo
                activity[index, first + 1 : final] = 320
                activity[index, final] += hi - final * 320
    return activity.div_(320) if fractional else activity


def serialized_diarization(segments):
    """Apply the official pyannote RTTM writer and Lhotse reader time precision."""
    result = []
    for row in segments:
        start = float(f"{row['start']:.3f}")
        duration = float(f"{row['end'] - row['start']:.3f}")
        result.append(
            dict(speaker=row["speaker"], start=start, end=round(start + duration, 8))
        )
    return result


def conditioning_masks(intervals, frames, samples, fractional):
    speakers = sorted({str(row["speaker"]) for row in intervals})
    activity = speaker_activity(intervals, speakers, frames, samples, fractional)
    masks = []
    for idx in range(len(speakers)):
        other_ids = [j for j in range(len(speakers)) if j != idx]
        others = (1 - activity[other_ids]).prod(dim=0)
        target = activity[idx] * others
        masks.append(torch.stack([
            (1 - activity).prod(dim=0),
            target,
            (1 - activity[idx]) * (1 - others),
            activity[idx] - target,
        ]))
    return speakers, masks


class Transcriber:
    def __init__(self, weights, *, paper_joint=False, device="cuda", compact_ctc=False):
        self.device = device
        self.paper_joint = paper_joint
        self.dtype = (
            torch.bfloat16
            if paper_joint and device == "cuda"
            else (torch.float16 if device == "cuda" else torch.float32)
        )
        # The release contains recursive relative imports. Load them together from the pinned snapshot.
        package = types.ModuleType("dicow_checkpoint_compact" if compact_ctc else "dicow_checkpoint")
        package.__path__ = [str(weights.resolve())]
        sys.modules[package.__name__] = package
        if compact_ctc:
            from .ctc_storage import load_decoder
            load_decoder(package.__name__, weights)
        model_class = importlib.import_module(
            package.__name__ + ".modeling_dicow"
        ).DiCoWForConditionalGeneration
        self.model = (
            model_class.from_pretrained(
                str(weights),
                local_files_only=True,
                torch_dtype=self.dtype,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(weights), local_files_only=True
        )
        self.features = AutoFeatureExtractor.from_pretrained(
            str(weights), local_files_only=True
        )
        vocab = self.tokenizer.get_vocab()
        upper = {}
        for token, index in vocab.items():
            key = (
                token[:1] + token[1:2].lower() + token[2:]
                if token.startswith("Ġ")
                else token[:1].lower() + token[1:]
            )
            if token != key and key in vocab:
                upper[vocab[key]] = index
        self.tokenizer.upper_cased_tokens = upper
        self.model.set_tokenizer(self.tokenizer)
        if paper_joint:
            self.model.generation_config.update(
                ctc_weight=0.2,
                length_penalty=0.1,
                num_beams=5,
                max_new_tokens=445,
                begin_suppress_tokens=None,
                forced_decoder_ids=None,
                max_initial_timestamp_index=None,
                return_timestamps=True,
            )

    @torch.inference_mode()
    def decode(self, waveform, intervals):
        if self.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        inputs = self.features(
            waveform,
            sampling_rate=16000,
            return_tensors="pt",
            return_attention_mask=True,
            truncation=False,
            padding="longest",
            pad_to_multiple_of=self.features.n_samples if self.paper_joint else None,
        )
        frames = inputs.input_features.shape[-1] // 2
        speakers, masks = conditioning_masks(intervals, frames, len(waveform), self.paper_joint)
        streams, timed = {}, {}
        target_batch = 2 if self.paper_joint else 1
        for offset in range(0, len(speakers), target_batch):
            ids = speakers[offset : offset + target_batch]
            size = len(ids)
            # CUDA autocast promotes the released CTC log-softmax to float32,
            # matching the score buffers allocated by the upstream decoder.
            precision = (
                torch.autocast("cuda", dtype=torch.bfloat16)
                if self.paper_joint and self.device == "cuda"
                else nullcontext()
            )
            with precision:
                tokens = self.model.generate(
                    input_features=inputs.input_features.expand(size, -1, -1).to(
                        self.device, dtype=self.dtype
                    ),
                    attention_mask=inputs.attention_mask.expand(size, -1).to(
                        self.device
                    ),
                    stno_mask=torch.stack(masks[offset : offset + size]).to(
                        self.device, dtype=self.dtype
                    ),
                    return_timestamps=True,
                    num_beams=5 if self.paper_joint else 1,
                    language="en",
                    task="transcribe",
                    condition_on_prev_tokens=False,
                )
            streams.update(
                zip(
                    ids,
                    self.tokenizer.batch_decode(
                        tokens, skip_special_tokens=True, decode_with_timestamps=False
                    ),
                    strict=True,
                )
            )
            timed.update(
                zip(
                    ids,
                    self.tokenizer.batch_decode(
                        tokens, skip_special_tokens=True, decode_with_timestamps=True
                    ),
                    strict=True,
                )
            )
        if self.device == "cuda":
            torch.cuda.synchronize()
        result = {
            # Whisper timestamps delimit English segments and may carry the
            # only boundary between two words. Keep the raw decoder as well.
            "streams": {
                speaker: " ".join(re.sub(r"<\|\d+(?:\.\d+)?\|>", " ", text).split())
                for speaker, text in timed.items()
            },
            "tokenizer_streams": streams,
            "timed_streams": timed,
            "seconds": time.perf_counter() - start,
            "cuda_bytes": torch.cuda.max_memory_allocated()
            if self.device == "cuda"
            else None,
        }
        if self.paper_joint:
            scorer = self.model.ctc_rescorer if speakers else None
            if scorer is not None and (
                scorer.ctc_weight != 0.2 or scorer.num_beams != 5
            ):
                raise RuntimeError(
                    "The released decoder did not use the requested joint beam settings"
                )
            result.update(
                decoder="dicow_v3_beam_joint_diar",
                target_batch=target_batch,
                dtype=str(self.dtype),
                device=self.device,
                ctc_weight=scorer.ctc_weight if scorer is not None else None,
                num_beams=scorer.num_beams if scorer is not None else None,
            )
        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("audio", type=Path)
    p.add_argument(
        "segments", type=Path, help="JSON list with start, end in seconds and speaker"
    )
    p.add_argument(
        "--paper-joint",
        action="store_true",
        help="Use the released five-beam CTC configuration",
    )
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--output", type=Path, help="Save a new prediction JSON")
    args = p.parse_args()
    if args.output and args.output.exists():
        p.error("Output already exists")
    audio, rate = sf.read(args.audio, dtype="float32")
    if audio.ndim != 1 or rate != 16000:
        p.error("Expected mono 16 kHz")
    from evaluation.io import digest

    masks = json.loads(args.segments.read_text())
    if isinstance(masks, dict):
        if masks.get("audio_sha256") != digest(args.audio):
            p.error("Estimated activity must come from the same waveform")
        masks = masks["segments"]
        if args.paper_joint:
            masks = serialized_diarization(masks)
    result = Transcriber(args.weights, paper_joint=args.paper_joint, device=args.device).decode(audio, masks)
    if args.output:
        result.update(source_sha256=digest(args.audio), mask_sha256=digest(args.segments))
        with args.output.open("x") as file:
            json.dump(result, file)
    else:
        print(json.dumps(result))
