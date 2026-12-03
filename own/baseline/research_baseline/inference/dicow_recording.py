"""DiCoW v3.3 on one recording with externally supplied speaker activity."""
import hashlib
import json
import math
import os
import sys


def transcribe(audio, activity_rttm, conditioning, work, artifacts):
    from pyannote.core import Annotation, Segment
    from transformers import AutoFeatureExtractor, AutoTokenizer

    annotation = Annotation(uri=audio.stem)
    raw = activity_rttm.read_bytes()
    for line, text in enumerate(raw.decode().splitlines(), 1):
        if not text.strip() or text.lstrip().startswith("#"):
            continue
        fields = text.split()
        if len(fields) < 8 or fields[0] != "SPEAKER" or fields[1] != audio.stem or fields[2] != "1":
            raise ValueError(f"RTTM line {line} must describe the selected mono recording {audio.stem}")
        start, duration = map(float, fields[3:5])
        if not (math.isfinite(start + duration) and start >= 0 and duration > 0):
            raise ValueError(f"Invalid RTTM interval on line {line}")
        annotation[Segment(start, start + duration), line] = fields[7]
    speakers = annotation.labels()
    result = dict(model="DiCoW v3.3", recording=audio.stem, conditioning=conditioning,
                  activity_sha256=hashlib.sha256(raw).hexdigest(), speakers=speakers, per_speaker={})
    if speakers:
        import torch

        sys.path.insert(0, str(artifacts / "src/dicow"))
        from inference import create_lower_uppercase_mapping
        from pipeline import DiCoWPipeline

        root = artifacts / "models/dicow"
        sys.path.insert(0, str(root.parent))
        from dicow.modeling_dicow import DiCoWForConditionalGeneration

        model = DiCoWForConditionalGeneration.from_pretrained(root, local_files_only=True)
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        create_lower_uppercase_mapping(tokenizer)
        model.set_tokenizer(tokenizer)
        extractor = AutoFeatureExtractor.from_pretrained(root, local_files_only=True)
        pipe = DiCoWPipeline(model, diarization_pipeline=lambda _: annotation, feature_extractor=extractor,
                             tokenizer=tokenizer, device="cpu")
        # The upstream demo writes resampled.wav next to its input.
        private = work / "input"
        private.mkdir()
        wav = private / "source.wav"
        os.symlink(audio, wav)
        with torch.inference_mode():
            decoded = pipe(str(wav), return_timestamps=True)
        result["per_speaker"] = dict(zip(speakers, decoded["per_spk_outputs"], strict=True))
    path = work / "transcript.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return path
