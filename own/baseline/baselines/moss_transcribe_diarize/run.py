"""Official MOSS greedy transcription with a local immutable checkpoint."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "vendor/moss_transcribe_diarize"))
from moss_transcribe_diarize import parse_transcript
from moss_transcribe_diarize.inference_utils import (
    DEFAULT_PROMPT,
    build_transcription_messages,
    generate_transcription,
)
from transformers import AutoModelForCausalLM, AutoProcessor


class Transcriber:
    def __init__(self, weights, device="cuda"):
        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                str(weights),
                trust_remote_code=True,
                local_files_only=True,
                dtype=self.dtype,
                attn_implementation="sdpa",
            )
            .to(self.device)
            .eval()
        )
        self.processor = AutoProcessor.from_pretrained(
            str(weights), trust_remote_code=True, local_files_only=True
        )

    def transcribe(self, path, prompt=DEFAULT_PROMPT, limit=2048):
        if self.device.type == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = generate_transcription(
            self.model,
            self.processor,
            build_transcription_messages(path, prompt),
            max_new_tokens=limit,
            do_sample=False,
            device=self.device,
            dtype=self.dtype,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return dict(
            **result,
            segments=[asdict(s) for s in parse_transcript(result["text"])],
            seconds=time.perf_counter() - start,
            token_cap=limit,
            cuda_bytes=torch.cuda.max_memory_allocated()
            if self.device.type == "cuda"
            else None,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path)
    p.add_argument(
        "--weights", type=Path, default=ROOT / "checkpoints/moss_transcribe_diarize"
    )
    p.add_argument("--prompt", default=DEFAULT_PROMPT)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if args.output and args.output.exists():
        p.error("Output exists")
    encoded = json.dumps(
            Transcriber(args.weights, args.device).transcribe(
                args.audio, args.prompt, limit=args.max_new_tokens
            ),
            ensure_ascii=False,
    )
    if args.output:
        partial = args.output.with_suffix(".partial")
        partial.write_text(encoded + "\n")
        partial.replace(args.output)
    else:
        print(encoded)
