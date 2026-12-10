"""DiCoW v3.3 on one recording with externally supplied speaker activity."""
import hashlib
import json
import os
import sys

from .activity import read_turns


def respect_longform_frame_mask(model):
    """Use the collator's physical frame count for a masked, single-row long-form input."""
    native = model._retrieve_max_frames_and_seek

    def frames(batch_size, attention_mask, total_input_frames, is_shortform):
        if batch_size == 1 and not is_shortform and attention_mask is not None:
            total_input_frames = int(attention_mask[0].sum().item())
        return native(batch_size, attention_mask, total_input_frames, is_shortform)

    model._retrieve_max_frames_and_seek = frames


def transcribe(audio, activity_rttm, conditioning, work, artifacts, *, respect_frame_mask=False):
    import soundfile as sf
    raw = activity_rttm.read_bytes()
    info = sf.info(audio)
    turns = read_turns(raw, audio.stem, info.frames / info.samplerate)
    from pyannote.core import Annotation, Segment

    annotation = Annotation(uri=audio.stem)
    for track, turn in enumerate(turns):
        annotation[Segment(turn["start"], turn["end"]), track] = turn["speaker"]
    speakers = annotation.labels()
    result = dict(model="DiCoW v3.3", recording=audio.stem, conditioning=conditioning,
                  activity_sha256=hashlib.sha256(raw).hexdigest(), speakers=speakers, per_speaker={})
    if speakers:
        import torch
        from transformers import AutoFeatureExtractor, AutoTokenizer

        sys.path.insert(0, str(artifacts / "src/dicow"))
        from inference import create_lower_uppercase_mapping
        from pipeline import DiCoWPipeline

        root = artifacts / "models/dicow"
        sys.path.insert(0, str(root.parent))
        from dicow.modeling_dicow import DiCoWForConditionalGeneration

        model = DiCoWForConditionalGeneration.from_pretrained(root, local_files_only=True)
        if respect_frame_mask:
            respect_longform_frame_mask(model)
            result["longform_frame_count"] = "attention_mask"
        tokenizer = AutoTokenizer.from_pretrained(root, local_files_only=True)
        create_lower_uppercase_mapping(tokenizer)
        model.set_tokenizer(tokenizer)
        extractor = AutoFeatureExtractor.from_pretrained(root, local_files_only=True)
        pipe = DiCoWPipeline(model, diarization_pipeline=lambda _: annotation, feature_extractor=extractor,
                             tokenizer=tokenizer, device="cpu")
        if respect_frame_mask and info.frames > extractor.n_samples:
            # This demo processes one physical recording for all speaker rows. It
            # replaces the feature extractor's mask with ones, including padded hops.
            valid = (info.frames + extractor.hop_length - 1) // extractor.hop_length
            native_preprocess = pipe.preprocess

            def preprocess(*args, **kwargs):
                for batch in native_preprocess(*args, **kwargs):
                    batch["attention_mask"][:, valid:] = False
                    yield batch

            pipe.preprocess = preprocess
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
