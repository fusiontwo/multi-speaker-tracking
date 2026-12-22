"""Negative cases only: no checkpoint, installed model or recording."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from test_v15 import Clock, SyntheticBackend, run, samples

from v15 import spatial as sp
from v15.context import Context, Transcript
from v15.core import Config, Engine
from v15.io import Writer
from v15.metrics import compare
from v15.score import read


class BadRisk(SyntheticBackend):
    def detect(self, a, s):
        return np.array([1.1, 0.1, 0.1])


class Switch(unittest.TestCase):
    def test_reset_invalidates_suspended_input(self):
        e = Engine(Config(queue=1), SyntheticBackend(), clock=Clock())
        feed = e.push(samples(8960), 0, 0)
        next(feed)
        e.reset("other")
        with self.assertRaises(RuntimeError):
            next(feed)
        self.assertEqual(e.recv, 0)

    def test_raw_posterior_unmodified(self):
        e, backend, out = run(np.zeros((5120, 16), "f"))
        self.assertFalse(out[0].audio)
        self.assertAlmostEqual(out[0].posterior[0, 0], 0.91, places=5)

    def test_unobserved_future_does_not_erase_body(self):
        x = samples(5120)
        x[4900, 0] = np.nan
        e, b, p = run(x)
        np.testing.assert_array_equal(b.calls[0][:3840, 0], x[:3840, 0])
        self.assertTrue(np.isfinite(b.calls[0]).all())

    def test_risk_bounds(self):
        e = Engine(Config(), BadRisk(), clock=Clock())
        with self.assertRaises(ValueError):
            list(e.push(samples(5120), 0, 0))

    def test_never_enroll_contested_block(self):
        e, b, p = run(samples(5120))
        self.assertIsNone(e.bank.tracks[1].h)
        self.assertIsNone(e.last_angle)

    def test_end_of_commit_deadline(self):
        clock = Clock()
        e = Engine(
            Config(verification="none", paced=True), SyntheticBackend(), clock=clock
        )
        original = e.verify.discard

        def slow(start):
            original(start)
            clock.now = 400000001

        e.verify.discard = slow
        p = next(e.push(samples(5120), 0, 0))
        self.assertTrue(p.trace["deadline_miss"])
        self.assertNotIn("accepted", p.trace)
        self.assertEqual(list(e.bank.tracks), [1])
        self.assertEqual(list(p.audio), [1])

    def test_v_nonfinite_is_defer(self):
        x = samples(5120)
        x[:, 12] = np.nan
        p = run(x)[2][0]
        self.assertEqual(p.trace["verification"]["verdict"], "defer")
        self.assertEqual(
            p.trace["proposal_hash"], run(samples(5120))[2][0].trace["proposal_hash"]
        )

    def test_window_preserves_global_ids_and_event_gaps(self):
        y = np.eye(2, dtype=bool)[[0, 0, 0, 0, 0, 1, 1, 1]]
        pred = y.copy()
        pred[[1, 3]] = [False, True]
        selected = np.zeros(8, bool)
        selected[[1, 3]] = True
        row = compare(y, y, pred, selection=selected)
        self.assertEqual(row["frames"], 2)
        self.assertEqual(row["confusion_frames"], 2)
        self.assertEqual(row["events"]["confusion"]["events"], 2)
        self.assertEqual(row["damage"], 1)
        self.assertEqual(row["tracks"][0]["turns"][0]["end"], 5)
        self.assertIsNone(compare(y, y, pred, selection=~np.ones(8, bool))["DER"])

    def test_no_false_reappearance(self):
        y = np.array([[1], [0], [1]], bool)
        r = compare(y, y, np.zeros_like(y))
        self.assertFalse(r["tracks"][0]["turns"][1]["return_missed"])

    def test_bad_archive_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unit"
            out = Writer(path)
            for p in run(samples(3841))[2]:
                out.commit(p)
            out.close()
            (path / "complete.json").write_text(
                '{"threshold":0.5,"miss_threshold":0.5}'
            )
            f = path / "packets.jsonl"
            rows = list(map(json.loads, f.read_text().splitlines()))
            rows[1]["start"] -= 160
            f.write_text("".join(json.dumps(t) + "\n" for t in rows))
            with self.assertRaises(ValueError):
                read(path)

    def test_invalid_config_fails_closed(self):
        for opt in (
            dict(budget_ms=-1),
            dict(min_phase=float("nan")),
            dict(max_copy=1.1),
            dict(context_limit=5),
            dict(queue=1.5),
        ):
            with self.subTest(opt=opt), self.assertRaises(ValueError):
                Config(**opt).groups(16)

    def test_delayed_duplicate_and_gated_copy(self):
        from v15.verify import Proposal, Verifier

        a = samples(3840)[:, 0]
        pos = np.zeros((2, 3))
        for b in (np.r_[np.zeros(5), a[:-5]], np.r_[a[:1280], np.zeros(2560)]):
            p = Proposal(0, len(a), 0, (0,), a, b, 0.0, 90.0, "geometry", 0.0, None)
            v = np.stack([a + b] * 2, axis=1)
            verdict = Verifier(pos, pos[0], Config()).check(p, v, 1)
            self.assertEqual(verdict.reason, "duplicate")

    def test_mismatched_finite_direction(self):
        from v15.verify import Proposal, Verifier

        a, b = samples(3840)[:, :2].T
        ref = np.zeros(3)
        # V positions are equidistant from both true sources on the y axis.
        pos = np.array([[0.058, 0, 0], [-0.058, 0, 0]])
        p = Proposal(0, len(a), 0, (0,), a, b, 90.0, 0.0, "geometry", 0.0, None)
        verdict = Verifier(pos, ref, Config()).check(p, np.stack([a + b] * 2, 1), 1)
        self.assertNotEqual(verdict.verdict, "accept")

    def test_missing_spatial_history(self):
        class Single(SyntheticBackend):
            def detect(self, a, s):
                return np.zeros(3)

        e = Engine(Config(), Single(), clock=Clock())
        list(e.push(samples(5120), 0, 0))
        self.assertIsNotNone(e.cov)
        list(e.push(np.zeros((3840, 16), "f"), 5120, 0))
        list(e.push(np.zeros((3840, 16), "f"), 8960, 0))
        self.assertIsNone(e.cov)

    def test_masked_logits_can_be_nan(self):
        import torch

        from v15.net import miss_loss

        v = torch.tensor([1.0, 0.0])
        loss = miss_loss(
            torch.tensor([0.0, float("nan")]), torch.tensor([0.0, float("nan")]), v
        )
        self.assertTrue(torch.isfinite(loss))

    def test_same_frame_asr_unavailable(self):
        ctx = Context("text")
        ctx.add(Transcript(3840, 100, 1, "did he?", 1))
        self.assertFalse(ctx.priors(0, 200, [1, 2]))
        self.assertFalse(ctx.priors(3840, 80, [1, 2]))
        self.assertTrue(ctx.priors(3840, 101, [1, 2]))

    def test_six_vs_two_assumptions(self):
        from v15.runner import configure

        cfg = json.loads(Path("configs/implementation.json").read_text())
        for synth in [True, False]:
            c = configure(cfg, "spend_six", synth)
            pool, v = c.groups(8 if synth else 16)
            self.assertEqual(len(pool), 8 if synth else 16)
            self.assertEqual(c.k, 6)
            self.assertEqual(v, [])

    def test_utility_ignores_good_audio_outside_the_miss(self):
        from v15.training import recovery_target

        images = np.random.default_rng(7).normal(size=(2, 640)).astype("f")
        mixture = images.sum(0)
        missing = np.zeros((4, 2), bool)
        missing[1:3, 0] = True
        wave = images[0].copy()
        self.assertEqual(recovery_target(wave, images, mixture, missing, 0), 1)
        wave[160:480] = 0
        self.assertEqual(recovery_target(wave, images, mixture, missing, 0), 0)
        self.assertEqual(recovery_target(wave, images, mixture, missing, None), 0)

    def test_missing_reference_strong_or_weak(self):
        from v15.training import candidate_reference

        y = np.ones((24, 2), bool)
        images = samples(3840)[:, :2].T.copy()
        images[0] *= 20
        self.assertEqual(candidate_reference(y, y & [False, True], images), 0)
        self.assertEqual(candidate_reference(y, y & [True, False], images), 1)
        self.assertIsNone(candidate_reference(y, y, images))

    def test_preflight_before_any_model(self):
        from v15.runner import preflight

        cfg = json.loads(Path("configs/implementation.json").read_text())
        with tempfile.TemporaryDirectory() as tmp:
            preflight(Path(tmp), cfg, ["E0", "E1"], True)
            with self.assertRaises(FileNotFoundError):
                preflight(Path(tmp), cfg, ["E3"], True)

    def test_raw_and_tracks_rttm(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "unit"
            writer = Writer(path)
            for packet in run(np.zeros((161, 16), "f"))[2]:
                writer.commit(packet)
            writer.close()
            self.assertEqual((path / "tracks.rttm").read_text(), "")
            r = (path / "slots.rttm").read_text().split()
            self.assertEqual(float(r[4]), 161 / 16000)

    def test_role_of_language(self):
        # Two plausible IDs and different synthesis tails. Changing text must not change the waveform.
        from models.spatial import UMA
        from v15.context import voice

        c = Config(context="text", verification="none", identity=0.01)
        g, v = c.groups(16)
        x = samples(5120)
        z = sp.observe(
            np.pad(x[:3840, g], ((160, 0), (0, 0))),
            UMA[g],
            np.ones(len(g), bool),
            [],
            None,
            x[3840:4000, g],
        )
        packets = []
        for previous in [2, 3]:
            e = Engine(c, SyntheticBackend(), clock=Clock())
            for k in range(1, 4):
                e.bank.commit(
                    None, z.second, voice(x[:, 0]), 0, 0.99, slot=0 if k == 1 else None
                )
                e.filters[k] = sp.Filter(
                    np.zeros_like(z.h), np.full(161, k, "complex64"), 0
                )
            e.ctx.add(Transcript(0, 0, previous, "how?", 1.0))
            packets.append(next(e.push(x, 0, 0)))
        self.assertNotEqual(*[p.trace["candidate"]["key"] for p in packets])
        self.assertEqual(*[p.trace["proposal_hash"] for p in packets])
        self.assertEqual(*[p.trace["miss"] for p in packets])

    def test_partial_only_unknown(self):
        class Multi(SyntheticBackend):
            def observe(self, g, n, valid):
                a = super().observe(g, n, valid)
                a.p[:, 1:3] = 0.9
                return a

        e = Engine(Config(), Multi(), clock=Clock())
        p = next(e.push(samples(5120), 0, 0))
        self.assertEqual(len(p.audio), 3)
        self.assertTrue(all(t.temporary for t in e.bank.tracks.values()))
        self.assertFalse(p.trace["selected"])
        self.assertTrue(all(np.isfinite(v).all() for v in p.audio.values()))

    def test_silenced_missed_run_gets_no_credit(self):
        import soundfile as sf

        from v15.score import true_audio

        x = samples(3840)[:, :2]
        y = np.ones((24, 2), bool)
        base = y.copy()
        base[:2, 1] = False
        scene = dict(x=x.sum(1, keepdims=True), images=x.T[:, :, None], y=y)
        rows = [dict(start=0, end=3840, clock="paced", commit_ns=1, deadline_ns=2)]
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("s0", "check"):
                path = Path(tmp) / name / "unit"
                path.mkdir(parents=True)
                for i in range(2):
                    a = x[:, i].copy()
                    if i == 1:
                        a[:320] = 0
                    sf.write(path / f"{i}.wav", a, 16000, subtype="FLOAT")
            scores = true_audio(path, scene, base, [0, 1], y, [0, 1], rows, 0)
            self.assertEqual(scores["on_time_recovery"], 0)

    def test_worker_locked(self):
        from unittest.mock import patch

        from v15.asr import Mailbox

        with patch("v15.asr.subprocess.Popen") as start:
            with self.assertRaises(PermissionError):
                Mailbox("unused", "unused", "configs/implementation.json", True)
            start.assert_not_called()

    def test_short_turn_is_not_lost(self):
        from queue import Queue

        from v15.asr import Mailbox

        m = Mailbox.__new__(Mailbox)
        m.generation = 0
        m.results = Queue(8)
        m.jobs = Queue(4)
        m.reset()
        x = samples(3840)[:, 0]
        for j in range(2):
            m.submit(3840 * j, 3840 * (j + 1), 1, x)
        m.submit(7680, 11520, 2, x)
        gen, end, key, data = m.jobs.get_nowait()
        self.assertEqual((gen, end, key, len(data)), (m.generation, 7680, 1, 30720))
        m.reset()
        self.assertEqual(m.pending, [])
