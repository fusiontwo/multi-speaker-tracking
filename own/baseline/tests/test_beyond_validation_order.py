import pytest
import torch

from baselines.beyond_der import train, train_cached
from baselines.beyond_der.data import FeatureConfig, recording_seed


@pytest.mark.parametrize("cached", [False, True])
def test_each_validation_recording_uses_its_inference_seed(monkeypatch, cached):
    class SeedProbe:
        def eval(self):
            return self

        def __call__(self, x, generator):
            return generator.initial_seed()

    sessions = [
        dict(dataset="dev", session=sid, recordings=[dict(recording="mic", channels=1)],
             utterances=[dict(start=0.0, end=1.0, speaker="a")], uem=[[0.0, 1.0]])
        for sid in ("A", "B")
    ]
    sample = torch.zeros(7, 23), None, [], 0.0, 1.0
    observed = []
    module = train_cached if cached else train

    def decode(seed, duration, frame_shift):
        observed.append(seed)
        return 1, [dict(start=0.0, end=duration, speaker="a")]

    monkeypatch.setattr(module, "decode_segments", decode)
    monkeypatch.setattr(train, "load_example", lambda *args: sample)
    for order in (sessions, list(reversed(sessions))):
        observed.clear()
        if cached:
            train_cached.validate_cached(SeedProbe(), order, [sample] * 2, FeatureConfig(), "cpu", 47)
        else:
            train.validation(SeedProbe(), order, FeatureConfig(), "cpu", 47)
        assert observed == [recording_seed(47, "dev", s["session"], "mic") for s in order]
