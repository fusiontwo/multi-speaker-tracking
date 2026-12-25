"""Contract checks independent of CUDA weights and of any recording."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
import main
from decoder.speaker import Transcript
from encoder.context_encoder import ContextEncoder
from encoder.acoustic_encoder import AcousticEncoder
from tools.trace_io import Trace
from study.words import candidates
from study.regression import characters


class Tower(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer_norm = nn.Identity()
        self.layers = nn.ModuleList(nn.Identity() for _ in range(15))


class StreamingModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = SimpleNamespace(audio_tower=Tower())
        self.seen = []

    def forward(
        self, input_features, speaker_cache, num_lookback_frames, num_lookahead_frames
    ):
        self.seen.append(
            (
                speaker_cache,
                input_features.shape[1],
                num_lookback_frames,
                num_lookahead_frames,
            )
        )
        num = input_features.shape[1] // 8
        x = torch.arange(num, dtype=torch.float).view(1, num, 1).expand(-1, -1, 512)
        tower = self.model.audio_tower
        tower.layer_norm(torch.cat([torch.full_like(x, 99), tower.layers[14](x)], 1))
        scores = torch.full((1, num * 8, 8), -4.0)
        scores[:, :, 7] = 4
        scores[:, :, 2] = 0
        return SimpleNamespace(speaker_cache=object(), logits=scores)


class StreamingTest(unittest.TestCase):
    def encoder(self, cls):
        enc = cls.__new__(cls)
        enc.model = StreamingModel()
        enc.reset()
        return enc

    def test_default_build(self):
        self.assertEqual(main.parse_args([])[0], "mtsd")
        with (
            patch("encoder.context_encoder.ContextEncoder") as ctx,
            patch("encoder.acoustic_encoder.AcousticEncoder"),
            patch("encoder.spatial_encoder.SpatialEncoder"),
        ):
            actual = main.build(None)
        self.assertEqual(tuple(actual), ("spatial", "acoustic", "context"))
        self.assertEqual(actual["context"], (ctx.return_value, None))

    def test_memory_chain_and_ids(self):
        enc = self.encoder(ContextEncoder)
        prior = None
        for i in range(280):
            z, s = enc.step(torch.zeros(1, 24, 128), Trace())
            self.assertEqual(enc.model.seen[-1], (prior, 24, 0, 0))
            prior = enc.cache
        self.assertEqual(z.shape, (3, 512))
        self.assertEqual(z.mean(), 1)
        self.assertEqual(main.active_ids(s), "S3,S8")
        self.assertFalse(enc.model.model.audio_tower.layer_norm._forward_hooks)
        tr = Transcript()
        tr.update(s, [(0, "▁A")], 0, Trace())
        self.assertEqual(tr.words[0][1], "S8")

    def test_acoustic_never_reuses_memory(self):
        enc = self.encoder(AcousticEncoder)
        for _ in range(8):
            z, y = enc.step(torch.zeros(1, 24, 128), Trace())
        self.assertEqual(
            enc.model.seen,
            [(None, n, 0, 0) for n in [24, 48, 72, 96, 120, 144, 144, 144]],
        )
        self.assertEqual(z.shape, (18, 512))
        self.assertEqual(y.shape, (24, 8))

    def test_global_word_mapping(self):
        look = {"context": {"S1": "B", "S2": "A"}, "acoustic": {}, "spatial": {}}
        lines = [
            dict(
                op="equal",
                asr_index=i,
                reference=r,
                context=k,
                spatial="S1",
                acoustic="UNK",
            )
            for i, (r, k) in enumerate(zip("AABB", ["S2", "S2", "S1", "S1"]))
        ]
        ((category, span),) = candidates(lines, look)
        self.assertEqual(category, "context")
        self.assertEqual((span[0]["context"], span[0]["context_mapped"]), ("S2", "A"))
        lines[2]["op"] = "replace"
        self.assertFalse(list(candidates(lines, look)))

    def test_csv_equivalence_requires_speaker(self):
        a = [dict(k="S8", t="two words")]
        b = [dict(k="S8", t=w) for w in ["two", "words"]]
        self.assertEqual(characters(a, "k", "t"), characters(b, "k", "t"))
        b[1]["k"] = "S1"
        self.assertNotEqual(characters(a, "k", "t"), characters(b, "k", "t"))
