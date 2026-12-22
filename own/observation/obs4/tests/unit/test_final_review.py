"""Independent, host-only adversarial cases. No model loader or external audio."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import numpy as np
from test_v15 import Clock, SyntheticBackend, samples

from v15.core import Config, Engine, Scheduler
from v15.io import Writer
from v15.score import read
from v15.spatial import Action
from v15.verify import Proposal, Verifier


class FinalReview(unittest.TestCase):
    def test_packet_does_not_own_session_routing(self):
        e = Engine(Config(), SyntheticBackend(), clock=Clock())
        p = next(e.push(samples(5120), 0, 0))
        p.trace["processed"][1] = 12
        p.trace["held"].clear()
        self.assertEqual((e.g, e.v), Config().groups(16))

    def test_bad_timestamp(self):
        e = Engine(Config(paced=True), SyntheticBackend(), clock=Clock())
        list(e.push(samples(160), 0, 100))
        with self.assertRaises(ValueError):
            list(e.push(samples(160), 160, 101))

    def test_invalid_policy_outputs(self):
        action = Action("basic", (0, 1), 0.0, (1.0,))
        for vec in ([2, 0, 0, 1], [0.9, 0, 0, -1], [0.9, -0.5, 0, 10]):
            with self.subTest(vec=vec), self.assertRaises(ValueError):
                Scheduler(Config(policy="adaptive"), lambda x: np.array([vec])).choose(
                    [action], 1.0, 80
                )

    def test_spatial_disagreement(self):
        a, b = samples(3840)[:, :2].T
        p = Proposal(0, 3840, 0, (0, 1), a, b, 0.0, 90.0, "geometry", 0.0, None)
        check = Verifier(np.zeros((2, 3)), np.zeros(3), Config())
        # First mic has the candidate at 2x gain, second has it in opposite phase.
        v = np.stack([a + 2 * b, a - 0.5 * b], 1)
        self.assertNotEqual(check.check(p, v, 1).verdict, "accept")

    def test_echo_delay_is_not_an_independent_source(self):
        a, b = samples(3840)[:, :2].T
        p = Proposal(0, 3840, 0, (0, 1), a, b, 0.0, 90.0, "geometry", 0.0, None)
        check = Verifier(np.zeros((2, 3)), np.zeros(3), Config())
        echo = np.pad(b[:-8], (8, 0))
        v = np.stack([a + 0.65 * b + echo] * 2, 1)
        self.assertNotEqual(check.check(p, v, 1).verdict, "accept")

    def test_reject_invalid_archived_observations(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic"
            c = Config(verification="none")
            writer = Writer(path)
            e = Engine(c, SyntheticBackend(), clock=Clock())
            for p in list(e.push(samples(3840), 0, 0)) + list(e.flush()):
                writer.commit(p)
            writer.close()
            (path / "complete.json").write_text(json.dumps(asdict(c)))
            f = path / "packets.jsonl"
            row = json.loads(f.read_text())
            read(path)
            for field, bad in [
                ("miss", [0.7]),
                ("miss", [0, 1, 1.1]),
                ("clock", "paced"),
                ("held", []),
                ("selected", [200]),
                ("threshold", 0.17),
                ("used", [12]),
                ("commit_ns", -5),
                ("cache", {"phase_channels": [12]}),
            ]:
                with self.subTest(field=field), self.assertRaises(ValueError):
                    f.write_text(json.dumps(row | {field: bad}) + "\n")
                    read(path)

    def test_config_boolean_types(self):
        for key in ("paced", "debug", "residual_only"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                Config(**{key: "false"}).groups(16)

    def test_nemo_fifo_transition(self):
        from v15.adapters import cache_transition

        self.assertEqual(cache_transition(0, 261), (0, 264, 0, False))
        self.assertEqual(cache_transition(0, 264), (222, 45, 222, False))
        self.assertEqual(cache_transition(222, 264), (264, 45, 222, True))
        with self.assertRaises(ValueError):
            cache_transition(265, 0)

    def test_detection_grid_preserves_absolute_offset_and_ties(self):
        from v15.metrics import detection_metrics

        mask = np.ones(17, bool)
        mask[:7] = False
        missed = np.zeros(10, bool)
        missed[1] = True
        stats = detection_metrics(missed, mask, np.array([0.1, 0.9, 0.2]))
        self.assertEqual(stats["miss_ap_80ms"], 1)
        self.assertEqual(stats["miss_ap"], 1 / 8)
        self.assertEqual(stats["detector_steps"], 3)
        self.assertIsNone(
            detection_metrics(~mask[mask], mask, np.ones(3))["miss_ap_80ms"]
        )

    def test_level_and_simultaneous_damage(self):
        from v15.score import true_audio
        import soundfile as sf

        x = samples(3840)[:, :2]
        y = np.ones((24, 2), bool)
        base = y.copy()
        base[4:6, 1] = False
        scene = dict(x=x.sum(1, keepdims=True), images=x.T[:, :, None], y=y)
        rows = [dict(start=0, end=3840, clock="paced", commit_ns=1, deadline_ns=2)]
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("s0", "check"):
                path = Path(tmp) / name / "unit"
                path.mkdir(parents=True)
                for i in range(2):
                    # A has stable finite quality. A short dropout is almost invisible
                    # in a 240 ms average, but overlaps the complete missing B interval.
                    wave = x[:, i] if i else x[:, 0] + 0.9 * x[:, 1]
                    sf.write(path / f"{i}.wav", wave, 16000, subtype="FLOAT")
            for muted in (1, 0):
                for i in range(2):
                    wave = x[:, i].copy() if i else x[:, 0] + 0.9 * x[:, 1]
                    if i == muted:
                        wave[640:960] *= 0.001 if i else 0.0
                    sf.write(path / f"{i}.wav", wave, 16000, subtype="FLOAT")
                with self.subTest(muted=muted):
                    scores = true_audio(path, scene, base, [0, 1], y, [0, 1], rows, 0)
                    self.assertEqual(scores["on_time_recovery"], 0)

    def test_realistic_trace_contract_and_final_partial(self):
        # Only a test double and a fake clock. Two packets, second one is a partial frame.
        class CacheDouble(SyntheticBackend):
            def observe(self, g, n, valid):
                a = super().observe(g, n, valid)
                i = len(self.calls) - 1
                a.cache = dict(
                    phase_channels=[1, 7, 8, 14],
                    prior_aosc=0,
                    prior_fifo=3 * i,
                    aosc=0,
                    fifo=3 * i + 3,
                    moved_to_aosc=0,
                    compression=False,
                    frames=list(range(3840 * i, 3840 * i + n, 1280)),
                    input_samples=len(g),
                    right_samples=len(g) - n,
                )
                return a

        from unittest.mock import patch

        c = Config(paced=True)
        clock = Clock()
        clock.now = 241_000_000
        e = Engine(c, CacheDouble(), clock=clock)
        list(e.push(samples(3841), 0, 0))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unit"
            writer = Writer(path)
            with patch("v15.io.time.monotonic_ns", clock):
                for packet in e.flush():
                    writer.commit(packet)
            writer.close()
            config = json.loads(json.dumps(asdict(c)))
            (path / "complete.json").write_text(json.dumps(config))
            self.assertEqual(len(read(path, expected_config=config)[0]), 25)
            f = path / "packets.jsonl"
            rows = list(map(json.loads, f.read_text().splitlines()))
            rows[-1]["cache"]["prior_fifo"] += 1
            f.write_text("".join(json.dumps(t) + "\n" for t in rows))
            with self.assertRaises(ValueError):
                read(path, expected_config=config)

    def test_partial_training_and_incompatible_reference(self):
        from v15.runner import preflight, validate

        cfg = json.loads(Path("configs/implementation.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "training.json").write_text("{}")
            with self.assertRaisesRegex(FileNotFoundError, "training_complete.json"):
                preflight(root, cfg, ["E3"], True)
        cfg["variants"]["fixed"]["ref"] = 2
        with self.assertRaisesRegex(ValueError, "inconsistent reference"):
            validate(cfg)
