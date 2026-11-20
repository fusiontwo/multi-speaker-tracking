"""Pad audio in time while keeping variable-length, overlapping annotations."""

import torch


def collate_ami(samples: list[dict]) -> dict:
    """Return audio [B,C,T], num_samples [B] and a valid-sample mask [B,T].

    True in audio_mask means real audio; False means padding. Speaker IDs remain
    global strings, not per-window integers. Mixing channel layouts/rates is rejected.
    """
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    reference = samples[0]
    n_channels = len(reference["channel_ids"])
    for sample in samples:
        if (sample["sample_rate"] != reference["sample_rate"]
                or sample["channel_ids"] != reference["channel_ids"]
                or sample["channel_names"] != reference["channel_names"]):
            raise ValueError("All samples in a batch must have the same sample rate and channel layout")
        audio = sample["audio"]
        if audio.dtype != torch.float32 or audio.ndim != 2 or audio.shape != (n_channels, sample["num_samples"]):
            raise ValueError("Expected float32 audio [channels, num_samples]")
        if sample["num_samples"] <= 0:
            raise ValueError("Cannot collate empty audio")
        if sample.get("sources") is not None:
            raise ValueError("AMI collate expects sources=None; separation targets need their own collation")
    lengths = torch.tensor([s["num_samples"] for s in samples], dtype=torch.long)
    batch = reference["audio"].new_zeros((len(samples), n_channels, int(lengths.max())))
    mask = torch.zeros((len(samples), batch.shape[-1]), dtype=torch.bool)
    for i, sample in enumerate(samples):
        length = sample["num_samples"]
        batch[i, :, :length] = sample["audio"]
        mask[i, :length] = True
    result = {key: [sample[key] for sample in samples]
              for key in ("recording_id", "start_sample", "channel_ids", "channel_names", "speaker_ids", "segments")}
    result.update(audio=batch, audio_mask=mask, num_samples=lengths,
                  sample_rate=reference["sample_rate"], sources=None)
    return result
