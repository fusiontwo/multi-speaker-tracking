"""Run the released DOVER-Lap CLI with independent RTTM inputs."""

import sys
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[2] / "vendor/dover_lap"

if __name__ == "__main__":
    sys.path.insert(0, str(SOURCE))
    from dover_lap.dover_lap import main

    main()
