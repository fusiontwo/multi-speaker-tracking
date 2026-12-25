import unittest
from pathlib import Path
import tempfile
import numpy as np
from review.score import evaluate, raster, pairs, conditions, boundary
from review.probe import roc
from review.words import blocks, align
from tools.analyze_phase import read
from tools.paths import ROOT


class Audit(unittest.TestCase):
    def test_permutation(self):
        r = np.array([[1, 0], [1, 1], [0, 1], [0, 0]], bool)
        score, _, exact, *_ = evaluate(r, r[:, ::-1])
        self.assertTrue(exact.all())
        self.assertEqual((score["jer"], score["der"]), (0, 0))

    def test_missing_annotation(self):
        self.assertEqual(raster(None, 24), ([], None))

    def test_uem_and_decimal_boundary(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "example.rttm"
            p.write_text(
                "SPEAKER example 1 0.005 0.010 <NA> <NA> a <NA> <NA>\nSPEAKER example 1 0.025 0.020 <NA> <NA> b <NA> <NA>\n"
            )
            ids, r = raster(p, 2)
            self.assertEqual(ids, ["a"])
            self.assertEqual(r.tolist(), [[True], [False]])

    def test_overlap_unmatched_silence(self):
        r = np.array([[1, 1], [1, 0], [0, 0], [1, 0]], bool)
        h = np.array([[1, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], bool)
        a, d, correct, loss, _, _ = evaluate(r, h)
        self.assertEqual(
            [a[x] for x in ("miss", "fa", "confusion", "der")], [25, 25, 25, 75]
        )
        self.assertEqual(a["overlap_der"], 50)
        self.assertEqual(a["single_der"], 50)
        self.assertEqual(a["silence_fa_s"], 0.01)
        self.assertIsNone(d["precision_pct"])
        self.assertEqual(d["recall_pct"], 0)
        self.assertEqual(loss.sum(), 3)
        self.assertEqual(a["der"], a["miss"] + a["fa"] + a["confusion"])
        self.assertAlmostEqual(a["jer"], 100 * (1 - (1 / 2 + 1 / 3) / 2))
        q = list(pairs({"a": correct, "b": np.ones(4, bool)}, conditions(r)))
        self.assertEqual(q[0]["B_given_A_wrong_pct"], 100)
        self.assertIsNone(q[0]["A_given_B_wrong_pct"])

    def test_no_predictions(self):
        a = evaluate(np.eye(2, dtype=bool), np.zeros((2, 8), bool))[0]
        self.assertEqual((a["der"], a["jer"], a["pred_ids"]), (100, 100, 0))

    def test_tied_scores(self):
        self.assertEqual(roc([1, 1], [1, 1]), (0.5, 0.5))
        self.assertEqual(roc([1, 1], [0, 0]), (1, 0))

    def test_words_and_boundaries(self):
        words = [
            dict(word=x, spatial=k, acoustic=str(i))
            for i, (x, k) in enumerate(zip("abcd", ["S1", "S1", "UNK", "S1"]))
        ]
        chunks = list(blocks(words, "spatial"))
        self.assertEqual(len(chunks), 3)
        self.assertEqual(" ".join(x[-1] for x in chunks), "a b c d")
        self.assertEqual(boundary([12], [10, 15])["matched_changes"], 1)
        rows = [(0, 1, "A", w) for w in "a b c x y d".split()]
        result = align(rows, words)
        self.assertEqual(sum(q["op"] == "delete" for q in result), 2)
        self.assertEqual("".join(x["word"] for x in result), "abcd")

    def test_layer_shapes(self):
        p = ROOT / "logs/review_v2/layers.csv"
        if not p.exists():
            self.skipTest("GPU replay required")
        layers = read(p)
        for s, n in [("OV20_session0", 232), ("task6_recording1", 265)]:
            observed = {
                q["layer"]: q["output"]
                for q in layers
                if q["session"] == s and q["phase"] == "initial"
            }
            self.assertEqual(observed["spatial.block01.query"], f"1x{n}x4x256")
            self.assertEqual(observed["spatial.block05"], f"1x{n}x256")
            self.assertEqual(observed["acoustic.block15"], "1x3x512")
            self.assertEqual(observed["context.activity"], "1x24x8")
            self.assertEqual(observed["native.slot_decisions"], "24x8")
        states = read(p.with_name("shape_states.csv"))
        self.assertTrue(
            all(
                int(q["context_length"])
                == int(q["cache_before"]) + int(q["fifo_before"]) + 3
                for q in states
            )
        )
        self.assertTrue(
            all(
                int(q["context_length"]) == 3
                for q in states
                if q["phase"] == "after_reset"
            )
        )
