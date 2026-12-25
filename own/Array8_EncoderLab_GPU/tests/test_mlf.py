import unittest
from unittest.mock import patch

import numpy as np

from study.mlf import END, HEADSETS, check_clock, score_window
from study.names import NAMES
from study.tables import table_data
from tools.paths import ROOT


class SupplementalEvaluation(unittest.TestCase):
    def test_window_precedes_assignment_and_includes_overlap(self):
        # Outside the interval the optimal mapping is reversed. Retain the
        # overlap and internal silence, with one false alarm on silence.
        ref = np.array([[1, 0]] * 8 + [[1, 0], [1, 1], [0, 0], [0, 1]], bool)
        hyp = ref.copy()
        hyp[:8] = [0, 1]
        hyp[10] = [0, 1]
        for row in score_window(ref, dict.fromkeys(NAMES, hyp), 8, 12):
            self.assertEqual(row["speaker_frames"], 4)
            self.assertEqual(row["fa"], 25)
            self.assertEqual(row["der"], 25)
            self.assertAlmostEqual(row["jer"], 100 * (1 - (1 + 2 / 3) / 2))
            self.assertEqual(row["overlap_der"], 0)

    def test_incomplete_window_fails(self):
        ref = np.ones((10, 2), bool)
        with self.assertRaises(ValueError):
            score_window(ref, dict.fromkeys(NAMES, ref[:9]), 1, 10)
        with self.assertRaises(ValueError):
            score_window(ref, {"spatial": ref}, 1, 10)

    def test_clock_without_evidence_fails(self):
        ref = np.zeros((END, len(HEADSETS)), bool)
        ref[-100:] = True
        with patch("study.mlf.energy", return_value=np.zeros(40000)):
            with self.assertRaisesRegex(ValueError, "clock"):
                check_clock(ref, ROOT)

    def test_unscored_session_never_inherits_other_session_labels(self):
        rows = {
            "recordings": [{"session": "wolf_4", "role": "unscored"}],
            "scores": [{"session": "wolf_4"}],
        }

        def read(key):
            if key not in rows:
                raise FileNotFoundError(key)
            return rows[key]

        self.assertEqual(table_data(read), ([], []))
        q = dict(session="wolf_6", uem_start="271.98", uem_end="320.0", ref_ids="8")
        rows["supplement_recordings"] = [q]
        rows["supplement_scores"] = [dict(q, system=name) for name in NAMES.values()]
        self.assertEqual(table_data(read)[0], [q])
        rows["supplement_scores"][0]["session"] = "wolf_4"
        with self.assertRaises(ValueError):
            table_data(read)
