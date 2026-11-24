"""Limit temporary workspace for independent 30-second Whisper chunks within one meeting."""
import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput


def bound_audio_batches(processor, model, batch_size):
    extractor = processor.feature_extractor
    encoder = model.model.whisper_encoder
    if batch_size < 1 or extractor.dither != 0 or encoder.training:
        raise ValueError("Expected evaluation mode, deterministic mel features and a positive batch size")
    extract = extractor._torch_extract_fbank_features
    encode = encoder.forward

    def features(waveform, device="cpu"):
        if len(waveform) <= batch_size:
            return extract(waveform, device)
        return np.concatenate([extract(waveform[i:i+batch_size], device)
                               for i in range(0, len(waveform), batch_size)], axis=0)

    def forward(input_features, **kwargs):
        if kwargs != {"return_dict": True} or len(input_features) <= batch_size:
            return encode(input_features, **kwargs)
        states = [encode(part, **kwargs).last_hidden_state for part in input_features.split(batch_size)]
        return BaseModelOutput(last_hidden_state=torch.cat(states))

    extractor._torch_extract_fbank_features = features
    encoder.forward = forward
