"""Inspect prepared splits and decode one real window from each split."""

import argparse
import json
from pathlib import Path
import sys

OWN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OWN_ROOT))

from src.dataloaders.common import load_config, validate_prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.config)
    print(json.dumps(validate_prepared(config), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
