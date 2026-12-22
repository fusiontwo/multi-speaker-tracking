import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
from test_v15 import Clock, SyntheticBackend, run, samples

from v15 import spatial as sp
from v15.context import Bank, Context, Transcript
from v15.core import Config, Engine, Scheduler
from v15.dsp.reference import vectors
from v15.io import Writer
from v15.metrics import deletions, split_check, waveform, windows222
from v15.runner import configure
from v15.score import read
from v15.verify import Proposal, Verifier


class Contracts(unittest.TestCase):
    def test_timeout(self):
        clock = Clock()
        e = Engine(
            Config(verification="none", paced=True), SyntheticBackend(), clock=clock
        )
        check = e.verify.check

        def late(*args):
            clock.now = 400000001
            return check(*args)

        e.verify.check = late
        x = samples(5120)
        p = list(e.push(x, 0, 0))[0]
        ref = run(x, policy="skip")[2][0]
        self.assertTrue(p.trace["deadline_miss"])
        self.assertEqual(p.trace["reason"], "expired")
        self.assertEqual(list(e.bank.tracks), [1])
        self.assertEqual(list(p.audio), [1])
        np.testing.assert_array_equal(p.audio[1], ref.audio[1])
        self.assertEqual(p.trace["input_ready_ns"], 320000000)
        self.assertNotIn("accepted", p.trace)

    def test_gate(self):
        x = samples(3840)
        a, b = x[:, 0], x[:, 1]
        pos = np.zeros((2, 3))
        p = Proposal(0, len(a), 0, (0,), a, b, 0.0, 90.0, "geometry", 0.0, None)

        def check(p, v):
            return Verifier(pos, pos[0], Config()).check(p, np.stack([v, v], 1), 1)

        self.assertEqual(check(p, a + b).verdict, "accept")
        self.assertEqual(check(replace(p, b=a), a + b).reason, "duplicate")
        self.assertEqual(check(p, a - b).verdict, "reject")
        self.assertEqual(check(replace(p, second=float("nan")), a + b).verdict, "defer")
        self.assertEqual(check(p, np.zeros_like(a)).verdict, "defer")
        v = Verifier(pos, pos[0], Config())
        v.check(p, x[:, :2], 1)
        with self.assertRaises(ValueError):
            v.check(p, x[:, :2], 1)

    def test_rank(self):
        bank = Bank(9, 0.72)
        self.assertIsNone(bank.rank(np.ones(1), 0, {})[0].key)
        for _ in range(2):
            bank.commit(None, 0, np.ones(1), 1, 0.8)
        ctx = Context("text")
        ctx.add(Transcript(2, 100, 1, "what is it?", 1))
        self.assertEqual(bank.rank(np.ones(1), 0, ctx.priors(3, 99, [1, 2]))[0].key, 1)
        self.assertEqual(bank.rank(np.ones(1), 0, ctx.priors(3, 100, [1, 2]))[0].key, 2)
        for i in range(20):
            bank.commit(None, 0, np.ones(1), 2 + i, 0.8)
        self.assertEqual(len(bank.tracks), 9)

    def test_scheduler(self):
        a = sp.Action("basic", (0, 1), 0, (1,))
        s = Scheduler(Config(policy="adaptive"))
        self.assertEqual(s.choose([a], 1, 50)[1], "UNCALIBRATED")
        s.utility = lambda x: np.array([[0.9, 0.01, 0.01, 10]])
        self.assertIsNone(s.choose([a], 1, 5)[0])
        self.assertEqual(s.choose([a], 1, 11)[0], a)

    def test_config(self):
        cfg = json.loads(Path("configs/implementation.json").read_text())
        self.assertFalse(cfg["allow_experiments"])
        for names in cfg["stages"].values():
            for name in names:
                for synth in (True, False):
                    g, v = configure(cfg, name, synth).groups(8 if synth else 16)
                    self.assertFalse(set(g) & set(v))
        with self.assertRaises(ValueError):
            Config(ref=15).groups(16)

    def test_join(self):
        split_check([("train", "origin", 0, 100), ("dev", "origin", 100, 200)])
        with self.assertRaises(ValueError):
            split_check([("train", "origin", 0, 100), ("dev", "origin", 99, 200)])
        self.assertEqual(windows222([0, 0], 100).sum(), 22)
        self.assertEqual(deletions(["a", "b"], ["b"]), 1)
        self.assertIsNone(waveform(None, None, None, None))

    def test_reference(self):
        d = vectors()
        np.testing.assert_allclose(d["pair"][0, 0, 1], [0, 1, 1], atol=1e-5)
        self.assertFalse(d["cov"][1, :, 1].any())

    def test_queue(self):
        e = Engine(Config(queue=2), SyntheticBackend(), clock=Clock())
        block = samples(13500)
        out = list(e.push(block, 0, 0))
        self.assertLess(max(o.trace["queue"] for o in out), 2)
        self.assertFalse(e.verify._pending)
        with self.assertRaises(ValueError):
            list(e.push(block, 0, 0))
        e.reset()
        self.assertEqual(e.fill, 0)
        self.assertFalse(e.ctx.events or e.filters or e.pending)

    def test_writer(self):
        import soundfile as sf

        out = run(samples(8193), verification="none")[2]
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "unit"
            writer = Writer(dest)
            for p in out:
                writer.commit(p)
            with self.assertRaises(ValueError):
                writer.commit(out[-1])
            writer.close()
            for f in dest.glob("*.wav"):
                self.assertEqual(sf.info(f).frames, 8193)
            (dest / "complete.json").write_text(
                '{"threshold":0.5,"miss_threshold":0.5}'
            )
            p, ids, rows, post = read(dest)
            self.assertEqual(post.shape, (52, 8))
            self.assertEqual(len(p), 52)

    def test_small_tensor_contract(self):
        import torch

        from v15.net import MissNet, Utility, action_loss, miss_loss

        # Tiny fresh layers, no checkpoint or optimizer. Only shape, mask and causality.
        self.assertIsNone(torch.version.cuda)
        with torch.no_grad():
            net = MissNet(3, 4).eval()
            args = [
                torch.zeros(1, 3, *shape)
                for shape in [(8, 8), (512,), (3,), (310,), (6,)]
            ]
            args[-1].fill_(1)
            pred, state, prev = net(*args)
            args[1][:, 2] = 1
            other = net(*args)[0]
            torch.testing.assert_close(pred[:, :2], other[:, :2])
            self.assertEqual(tuple(state.shape), (1, 1, 4))
            self.assertEqual(tuple(prev.shape), (1, 1, 8))
            self.assertEqual(
                miss_loss(pred, torch.ones_like(pred), torch.zeros_like(pred)).item(), 0
            )
            utility = Utility(3).eval()(torch.zeros(2, 23))
            self.assertTrue(
                torch.isfinite(action_loss(utility, torch.zeros_like(utility)))
            )

    def test_overlap_across_boundary(self):
        x = samples(7680)[:, :1]
        x[3840] = 1
        a = sp.stft(np.pad(x[:3840], ((160, 0), (0, 0))), x[3840:4000])
        b = sp.stft(x[3680:])
        w = np.ones((161, 1), "complex64")
        first, old = sp.render(a, w, 0, 3840)
        second, _ = sp.render(b, w, 3840, 3840, old)
        np.testing.assert_allclose(np.r_[first, second], x[:, 0], atol=1e-6)

    def test_delayed_packet_and_state(self):
        x = samples(10000)
        y = x.copy()
        y[5120:] *= -1
        states = []
        for wave in (x, y):
            engine = Engine(Config(queue=1), SyntheticBackend(), clock=Clock())
            gen = engine.push(wave, 0, 0)
            next(gen)
            states.append(
                (
                    engine.cov,
                    engine.history,
                    engine.bank.tracks[1].embedding,
                    engine.filters[1].tail,
                )
            )
        for a, b in zip(*states):
            np.testing.assert_array_equal(a, b)

    def test_miniature_backend_contract(self):
        from types import SimpleNamespace

        import torch

        from models.spatial import UMA
        from v15.adapters import Backend, features

        class FrozenDouble:
            def __init__(self):
                self.nemo = self
                self.inputs = []
                self.pc = []

            def init(self, n):
                return SimpleNamespace(
                    spkcache=torch.zeros(n, 1, 1), fifo=torch.zeros(n, 2, 1)
                )

            def step(self, state, pcm, hist):
                self.inputs.append(pcm.copy())
                length = state.fifo.size(1) + state.spkcache.size(1)
                self.encoded = torch.arange(length + 4)[:, None].expand(-1, 512)[None]
                state.fifo = torch.zeros(1, state.fifo.size(1) + 3, 1)
                return state, dict(
                    p=np.full((1, 24, 8), 0.5, "f"),
                    logits=np.zeros((1, 24, 8), "f"),
                    activity=np.zeros((1, 24, 3), "f"),
                    h=np.zeros((1, 24, 192), "f"),
                )

            def phase(self, x, xyz):
                self.pc.append(x.copy())
                return dict(emb=np.ones(256, "f"), az=np.ones(38, "f") / 38)

        f = FrozenDouble()
        c = Config()
        b = Backend(c, f, UMA)
        b.reset()
        x = samples(8960)[:, c.groups(16)[0]]
        for j in (0, 3840):
            a = b.observe(x[j : j + 5120], 3840, np.ones(14, bool))
            np.testing.assert_array_equal(
                a.h[:, 0], np.array([3, 4, 5]) + 3 * (j // 3840)
            )
            np.testing.assert_array_equal(f.inputs[-1][0, 320:5440], x[j : j + 5120, 0])
            self.assertFalse(f.inputs[-1][0, -160:].any())
            v = features(a, SimpleNamespace(features=np.ones(16, "f")), "full")
            self.assertEqual(v[3].shape, (3, 310))
            np.testing.assert_allclose(v[4][:, 5], 0.07)
            np.testing.assert_allclose(
                features(a, SimpleNamespace(features=np.ones(16, "f")), "phase")[4][
                    :, 5
                ],
                0.08,
            )
            self.assertEqual(a.cache["phase_frames"], 33)
        np.testing.assert_array_equal(f.inputs[1][0, :320], x[3520:3840, 0])
        np.testing.assert_array_equal(f.pc[1][:160], f.pc[0][-160:])
        b.reset()
        self.assertFalse(b.hist.any() or b.pc_hist.any())

    def test_default_cli(self):
        import sys
        from unittest.mock import patch

        from v15.cli import main

        with patch.object(sys, "argv", ["v15.cli"]):
            main()
        with patch.object(sys, "argv", ["v15.cli", "infer", "--execute"]):
            with self.assertRaises(PermissionError):
                main()
        self.assertNotIn("models.nemo", sys.modules)
        self.assertNotIn("models.phase", sys.modules)

    def test_actions_and_masks(self):
        from models.spatial import UMA

        c = Config()
        g, v = c.groups(16)
        valid = np.ones(len(g), bool)
        valid[3] = False
        x = samples(4000)[:, g]
        x[:, 3] = 0
        s = sp.observe(x, UMA[g], valid, [None, None], None)
        for method in ("dynamic", "fixed", "random", "snr", "all"):
            actions = sp.choices(s, UMA[g], valid, 4, method, np.random.default_rng(7))
            for action in actions:
                self.assertIn(0, action.channels)
                self.assertEqual(len(action.features), 23)
                self.assertNotIn(3, action.channels)
                self.assertFalse(set(v) & {g[i] for i in action.channels})
            for policy in ("basic", "enhanced"):
                chosen, _ = Scheduler(replace(c, policy=policy)).choose(actions, 1, 80)
                _, w, _ = sp.separate(s, UMA[g], chosen, s.covariance)
                self.assertTrue(np.isfinite(w).all())
                self.assertFalse(w[:, 3].any())

    def test_score_exact_components(self):
        import soundfile as sf

        from v15.score import true_audio

        x = samples(3840)[:, :2]
        y = np.ones((24, 2), bool)
        base = y.copy()
        base[:, 1] = False
        scene = dict(x=x.sum(1, keepdims=True), images=x.T[:, :, None], y=y)
        rows = [dict(start=0, end=3840, clock="paced", commit_ns=1, deadline_ns=2)]
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("s0", "check"):
                path = Path(tmp) / name / "unit"
                path.mkdir(parents=True)
                for i in range(2):
                    sf.write(path / f"{i}.wav", x[:, i], 16000, subtype="FLOAT")
            scores = true_audio(path, scene, base, [0, 1], y, [0, 1], rows, 0)
            self.assertEqual(scores["on_time_recovery"], 1)
            self.assertEqual(scores["on_time_accepted_recovery"], 0)
            rows[0]["accepted"] = 1
            self.assertEqual(
                true_audio(path, scene, base, [0, 1], y, [0, 1], rows, 0)[
                    "on_time_accepted_recovery"
                ],
                1,
            )
            rows[0]["commit_ns"] = 3
            self.assertEqual(
                true_audio(path, scene, base, [0, 1], y, [0, 1], rows, 0)[
                    "on_time_recovery"
                ],
                0,
            )
