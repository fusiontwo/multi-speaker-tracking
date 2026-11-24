"""Use the released SPATEX CLI with the epoch-85 variable-array model."""

from pathlib import Path
import sys

UPSTREAM = Path(__file__).resolve().parents[2] / "vendor/spatex"

if __name__ == "__main__":
    sys.path.insert(0, str(UPSTREAM))
    from pact.infer import main

    sys.argv[1:1] = [
        "--config",
        str(UPSTREAM / "configs/spatex_variable.json"),
        "--checkpoint",
        str(UPSTREAM / "checkpoints/spatex_variable.pt"),
    ]
    main()
