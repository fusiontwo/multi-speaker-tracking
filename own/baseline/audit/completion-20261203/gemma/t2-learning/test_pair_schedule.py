"""Regression for physical-pair order and exposure in the reduced real T2 run."""
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from learn import pair_schedule


class PairScheduleTest(unittest.TestCase):
    def test_each_pair_reverses_between_consecutive_updates(self):
        schedule = pair_schedule()
        self.assertEqual(len(schedule), 8)
        for update, batch in enumerate(schedule):
            self.assertEqual([pair for pair, _ in batch], [(update+j) % 4 for j in range(4)])
            self.assertEqual({(pair, mode) for pair, modes in batch for mode in modes},
                             {(pair, mode) for pair in range(4) for mode in ("native", "rotated")})
        for pair in range(4):
            orders = [dict(batch)[pair] for batch in schedule]
            for previous, following in zip(orders, orders[1:]):
                self.assertEqual(previous, following[::-1])


if __name__ == "__main__":
    unittest.main()
