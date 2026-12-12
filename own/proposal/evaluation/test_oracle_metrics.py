import unittest

import pandas as pd

from oracle_metrics import score_meeting


class OracleMetricTests(unittest.TestCase):
    def setUp(self):
        self.rows = pd.DataFrame({
            "utterance_id": ["u2", "u1", "u3"], "start_time": [2.0, 0.0, 5.0],
            "end_time": [4, 1, 6], "duration": [2, 1, 1],
            "speaker": ["B", "A", "A"], "L_predicted_speaker": ["A", "B", "B"],
            "L_inference_status": ["ok"] * 3, "words": ["two", "one", ""],
        })

    def test_swapping_the_names_does_not_change_der_or_cpwer(self):
        scores = score_meeting(self.rows, "L")
        self.assertEqual((scores["der_seconds"], scores["edits"]), (0, 0))
        self.assertEqual((scores["n"], scores["reference_words"]), (3, 2))

    def test_missing_stream_counts_toward_time_and_word_errors(self):
        self.rows.loc[0, "L_inference_status"] = "inference_error"
        scores = score_meeting(self.rows, "L")
        self.assertEqual((scores["missed_seconds"], scores["reference_seconds"]), (2, 4))
        self.assertEqual((scores["deletions"], scores["reference_words"]), (1, 2))
        self.rows["L_inference_status"] = "invalid"
        scores = score_meeting(self.rows, "L")
        self.assertEqual((scores["der_seconds"], scores["edits"]), (4, 2))

    def test_collapsing_speakers_and_rejecting_overlap(self):
        self.rows["L_predicted_speaker"] = "A"
        scores = score_meeting(self.rows, "L")
        self.assertEqual((scores["confused_seconds"], scores["edits"]), (2, 2))
        self.rows.loc[0, "start_time"] = 0.5
        with self.assertRaises(ValueError):
            score_meeting(self.rows, "L")
