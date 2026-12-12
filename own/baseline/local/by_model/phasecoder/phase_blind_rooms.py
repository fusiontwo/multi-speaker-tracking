"""Rebuild the independent activity test bank of 48 held-out shoebox rooms."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from phase_compact_ism import fast_room
from phase_shuffle_train import R

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--first", type=int, default=2710000)
    a = p.parse_args()
    R.write_shard(a.output, [fast_room(i) for i in range(a.first, a.first + 48)])
