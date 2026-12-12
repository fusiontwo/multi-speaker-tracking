"""WavLM path of the s3prl upstream expert with its documented 25 layer hooks."""

import torch
from .WavLM import WavLM, WavLMConfig


class UpstreamExpert(torch.nn.Module):
    def __init__(self, base):
        super().__init__()
        data = torch.load(base, map_location="cpu", weights_only=False)
        self.cfg = WavLMConfig(data["cfg"])
        self.model = WavLM(self.cfg)
        self.model.load_state_dict(data["model"], strict=True)
        self.states = []
        for layer in self.model.encoder.layers:
            layer.register_forward_hook(self.capture)
        self.model.encoder.register_forward_hook(self.final)

    def capture(self, module, inputs, outputs):
        self.states.append(inputs[0].transpose(0, 1))

    def final(self, module, inputs, outputs):
        self.states.append(outputs[0])

    def forward(self, wavs):
        self.states = []
        x = torch.stack(wavs)
        if self.cfg.normalize:
            x = torch.nn.functional.layer_norm(x, (x.shape[-1],))
        self.model.extract_features(x, padding_mask=torch.zeros_like(x, dtype=torch.bool), mask=False)
        return {"hidden_states": self.states}
