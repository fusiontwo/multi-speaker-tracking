"""Small synthetic cross-module counterexamples. No runtime backend or corpus."""

from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import soundfile as sf
from test_v15 import Clock, SyntheticBackend, samples

from v15.core import Config, Engine
from v15.io import Writer
from v15.metrics import compare
from v15.score import read, true_audio


class Turn(SyntheticBackend):
    def observe(self, g, n, valid):
        obs = super().observe(g, n, valid)
        obs.p[8:, 0] = 0
        return obs

    def detect(self, a, s):
        return np.array([0.0, 0.95, 0.95])


class Contracts(unittest.TestCase):
    def test_disjoint_times_are_not_overlap(self):
        e = Engine(Config(verification="none"), Turn(), clock=Clock())
        packet = next(e.push(samples(5120), 0, 0))
        self.assertEqual(packet.trace["miss"], [0.0, 0.95, 0.95])
        self.assertIsNone(packet.trace["proposal_hash"])
        self.assertEqual(len(e.bank.tracks), 1)

    def test_singleton_gate_tracks_ten_ms_activity(self):
        class Short(Turn):
            def detect(self, a, s):
                return np.full(3, 0.9)

        e = Engine(Config(verification="none"), Short(), clock=Clock())
        packet = next(e.push(samples(5120), 0, 0))
        k = packet.trace["accepted"]
        self.assertFalse(packet.audio[k][1280:].any())
        self.assertFalse(packet.activity[k][8:].any())

    def test_scale_invariance_cannot_hide_damage(self):
        x = samples(3840)[:, :2]
        y = np.ones((24, 2), bool)
        base = y.copy()
        base[:, 1] = False
        scene = dict(x=x.sum(1, keepdims=True), images=x.T[:, :, None], y=y)
        rows = [
            dict(
                start=0, end=3840, clock="paced", commit_ns=1, deadline_ns=2, accepted=2
            )
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("s0", "test"):
                path = Path(tmp) / name / "unit"
                path.mkdir(parents=True)
                a = x[:, 0] + 0.1 * x[:, 1]
                if name == "test":
                    a *= 0.001
                sf.write(path / "1.wav", a, 16000, subtype="FLOAT")
                sf.write(path / "2.wav", x[:, 1], 16000, subtype="FLOAT")
            result = true_audio(path, scene, base, [1, 2], y, [1, 2], rows, 0)
            self.assertEqual(result["on_time_accepted_recovery"], 0)

    def test_short_tail_keeps_denominator(self):
        x = samples(161)[:, :2]
        y = np.ones((2, 2), bool)
        base = np.zeros_like(y)
        scene = dict(x=x.sum(1, keepdims=True), images=x.T[:, :, None], y=y)
        rows = [dict(start=0, end=161, clock="paced", commit_ns=1, deadline_ns=2)]
        empty = base[:, :0]
        result = true_audio(Path("unused"), scene, empty, [], empty, [], rows, 0)
        self.assertEqual(result["eligible"], 4)
        self.assertEqual(result["on_time_recovery"], 0)

    def test_inactive_slot_has_no_identity(self):
        y = np.eye(2, dtype=bool)
        p = y.copy()
        p[:, 1] = False
        result = compare(y, p, p)
        self.assertIsNone(result["tracks"][1]["hyp"])
        self.assertTrue(result["tracks"][1]["unmapped"])

    def test_corrupt_activity_rejected_even_when_valid_probability(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unit"
            c = Config(verification="none")
            e = Engine(c, SyntheticBackend(), clock=Clock())
            writer = Writer(path)
            packet = next(e.push(samples(5120), 0, 0))
            writer.commit(packet)
            for p in e.flush():
                writer.commit(p)
            writer.close()
            (path / "complete.json").write_text(json.dumps(asdict(c)))
            read(path)
            f = path / "packets.jsonl"
            original = f.read_text()
            for kind in ("primary", "addition", "lost_id", "hidden_mic"):
                rows = list(map(json.loads, original.splitlines()))
                r = rows[0]
                if kind == "lost_id":
                    del r["accepted"]
                elif kind == "hidden_mic":
                    r["valid"].remove(0)
                    r["selected"] = r["selected"][1:]
                    r["processed"] = [i for i in r["processed"] if i != 14]
                else:
                    k = 1 if kind == "primary" else r["accepted"]
                    r["activity"][str(k)][0] = 0.02
                f.write_text("".join(json.dumps(t) + "\n" for t in rows))
                with self.subTest(kind=kind), self.assertRaises(ValueError):
                    read(path)

    def test_missing_held_file_can_only_defer(self):
        from v15.io import channel_blocks

        with tempfile.TemporaryDirectory() as tmp:
            x = samples(5120)
            paths = [Path(tmp) / f"{i}.wav" for i in range(16)]
            for i, path in enumerate(paths):
                sf.write(path, x[:, i], 16000, subtype="FLOAT")
            for absent in (False, True):
                qc = {"frames": len(x)}
                if absent:
                    paths[12].unlink()
                stream = channel_blocks(paths, qc, (12, 15))
                e = Engine(Config(), SyntheticBackend(), clock=Clock())
                (packet,) = [p for start, a in stream for p in e.push(a, start, 0)]
                if not absent:
                    digest = packet.trace["proposal_hash"]
                else:
                    self.assertEqual(packet.trace["proposal_hash"], digest)
                    self.assertEqual(packet.trace["verification"]["verdict"], "defer")
                    self.assertEqual(qc["missing"][12], 5120)

    def test_failure_between_queue_and_commit_requires_reset(self):
        class Broken(SyntheticBackend):
            broken = True

            def observe(self, g, n, valid):
                if self.broken:
                    self.broken = False
                    raise RuntimeError("synthetic interruption")
                return super().observe(g, n, valid)

        e = Engine(Config(), Broken(), clock=Clock())
        with self.assertRaisesRegex(RuntimeError, "interruption"):
            list(e.push(samples(5120), 0, 0))
        with self.assertRaises(RuntimeError):
            list(e.push(samples(3840), 5120, 0))
        e.reset()
        self.assertEqual(next(e.push(samples(5120), 0, 0)).start, 0)

    def test_corrupt_published_track_and_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unit"
            c = Config(verification="none")
            e = Engine(c, SyntheticBackend(), clock=Clock())
            writer = Writer(path)
            packets = list(e.push(samples(3840), 0, 0)) + list(e.flush())
            for packet in packets:
                writer.commit(packet)
            writer.close()
            (path / "complete.json").write_text(json.dumps(asdict(c)))
            read(path, channels=16)
            added = path / f"{packets[0].trace['accepted']}.wav"
            sf.write(added, np.zeros(3840, "f"), 16000, subtype="FLOAT")
            with self.assertRaisesRegex(ValueError, "differs"):
                read(path, channels=16)
            added.unlink()
            with self.assertRaisesRegex(ValueError, "missing"):
                read(path, channels=16)

    def test_turn_context_never_displaces_past_before_decision(self):
        from v15.context import Transcript

        e = Engine(
            Config(context="turn", verification="none"),
            SyntheticBackend(),
            clock=Clock(),
        )
        for k in range(32):
            e.ctx.add(Transcript(0, 0, 1 + (k == 1), "turn", 1.0))
        expected = e.ctx.priors(0, 0, [1])
        p = next(e.push(samples(5120), 0, 0))
        self.assertEqual(p.trace["priors"], expected)
        self.assertEqual(e.ctx.events[-1].end, 3840)
        self.assertEqual(e.ctx.events[-1].track, 1)
        self.assertEqual(len(e.ctx.events), 32)

    def test_recycled_slot_does_not_synthesize_with_old_transfer(self):
        class Single(SyntheticBackend):
            def detect(self, a, s):
                return np.zeros(3)

        def make():
            return Engine(
                Config(policy="skip"),
                Single(),
                clock=Clock(),
                speaker=lambda _: np.array([1.0, 0.0]),
            )

        old, cold = make(), make()
        h = np.zeros((161, len(old.g)), "complex64")
        h[:, 0] = 1
        old.bank.commit(None, 0.0, np.array([-1.0, 0.0]), 0, 0.95, h, 0)
        x = samples(5120)
        a = next(old.push(x, 0, 0))
        b = next(cold.push(x, 0, 0))
        self.assertEqual(list(a.audio), [2])
        np.testing.assert_array_equal(a.audio[2], b.audio[1])

    def test_never_splice_different_sessions(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unit"
            writer = Writer(path)
            e = Engine(Config(), SyntheticBackend(), clock=Clock())
            packets = list(e.push(samples(5120), 0, 0)) + list(e.flush())
            try:
                writer.commit(packets[0])
                packets[1].source_id = "unrelated"
                with self.assertRaises(ValueError):
                    writer.commit(packets[1])
                self.assertEqual(writer.pos, 3840)
            finally:
                writer.close()

    def test_adapter_engine_writer_reader_round_trip(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        import torch
        from v15.adapters import Backend

        self.assertIsNone(torch.version.cuda)

        class TensorDouble:
            # Only the external model kernels are replaced. All array slicing,
            # activity, clock and serialization code runs in production modules.
            def __init__(self):
                self.nemo = self

            def init(self, batch):
                return SimpleNamespace(
                    spkcache=torch.zeros(batch, 0, 1), fifo=torch.zeros(batch, 0, 1)
                )

            def step(self, state, pcm, hist):
                prior = state.fifo.size(1)
                state.fifo = torch.zeros(1, prior + 3, 1)
                self.encoded = torch.zeros(1, prior + 4, 512)
                logits = np.full((1, 24, 8), -4.0, "f")
                logits[:, 0:16, 0] = 4
                activity = np.zeros((1, 24, 3), "f")
                activity[:, 8:, 2] = 1
                return state, dict(
                    p=1 / (1 + np.exp(-logits)),
                    logits=logits,
                    activity=activity,
                    h=np.zeros((1, 24, 192), "f"),
                )

            def phase(self, pcm, xyz):
                self.phase_pcm = pcm.copy()
                self.phase_xyz = xyz.copy()
                return dict(
                    emb=np.ones(256, "f"),
                    az=np.ones(38, "f") / 38,
                    el=np.ones(18, "f") / 18,
                    dist=np.ones(13, "f") / 13,
                )

        x = samples(5121)[:, :8].copy()
        xyz = np.array(
            [
                [np.cos(i * np.pi / 4) * 0.04, np.sin(i * np.pi / 4) * 0.04, 0.0]
                for i in range(8)
            ],
            "f",
        )
        for detector in ["activity", "probe"]:
            with self.subTest(detector=detector), tempfile.TemporaryDirectory() as tmp:
                c = Config(
                    ref=2,
                    held=(5, 7),
                    phase=(4, 0, 6, 2),
                    detector=detector,
                    verification="none",
                    paced=True,
                    debug=True,
                )
                f = TensorDouble()
                backend = Backend(c, f, xyz)
                clock = Clock()
                engine = Engine(c, backend, xyz, "unit", clock=clock)
                path = Path(tmp) / "unit"
                writer = Writer(path)
                try:
                    with patch("v15.io.time.monotonic_ns", clock):
                        for start in range(0, len(x), 160):
                            chunk = x[start : start + 160]
                            clock.now = (start + len(chunk)) * 62500
                            for packet in engine.push(chunk, start, start * 62500):
                                writer.commit(packet)
                        for packet in engine.flush():
                            writer.commit(packet)
                finally:
                    writer.close()
                config = json.loads(json.dumps(asdict(c)))
                (path / "complete.json").write_text(json.dumps(config))
                y, ids, rows, post = read(path, expected_config=config, channels=8)
                self.assertEqual([r["cutoff"] for r in rows], [5120, 5121])
                self.assertEqual(y.shape[0], 33)
                self.assertEqual(post.shape, (33, 8))
                self.assertEqual(rows[0]["processed"], [2, 0, 1, 3, 4, 6])
                if detector == "activity":
                    k = rows[0]["accepted"]
                    np.testing.assert_array_equal(
                        np.flatnonzero(y[:24, ids.index(k)]), np.arange(8, 16)
                    )
                else:
                    self.assertNotIn("accepted", rows[0])
                    np.testing.assert_array_equal(f.phase_xyz, xyz[list(c.phase)])
                    np.testing.assert_array_equal(
                        f.phase_pcm[:160], x[3680:3840, list(c.phase)]
                    )
                    self.assertFalse(f.phase_pcm[1441:].any())

    def test_recording_origin_and_capacity(self):
        from v15.score import compare_recording

        mask = np.zeros(18, bool)
        mask[5:14] = True
        y = np.eye(9, dtype=bool)
        base = np.zeros((18, 0), bool)
        p = np.zeros((18, 8), bool)
        p[mask] = y[:, :8]
        for raw in (False, True):
            result = compare_recording(y, base, p if raw else base, None, mask, raw)
            self.assertEqual(result["tracks"][1]["turns"][0]["start"], 6)
            self.assertEqual(result["capacity_deficit"], 1 if raw else None)
            self.assertEqual(result["events"]["capacity"]["frames"], 0)
            self.assertEqual(result["lost_speakers"], 1 if raw else 9)
