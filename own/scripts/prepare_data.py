"""Prepare local AMI manifests using configs/ami.yaml."""

import logging
import argparse
import importlib
import sys
from pathlib import Path

import yaml

# Resolve imports from this script, so it works from any current directory.
OWN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OWN_ROOT))

from src.dataloaders import load_ami_config, prepare_ami


def main(config_path=OWN_ROOT / "configs/ami.yaml"):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    with Path(config_path).open() as stream:
        name = yaml.safe_load(stream).get("name")
    if name:
        from src.dataloaders.common import load_config
        config = load_config(config_path)
        module = importlib.import_module(f"src.dataloaders.{config['name']}")
        summary = module.prepare(config)
        logging.info("Prepared %s: %s", name, summary["splits"])
        return summary
    config = load_ami_config(config_path)
    data = dict(config["data"])
    output_dir = Path(data.pop("manifest_dir"))
    prepare_ami(output_dir=output_dir, **data, **config["annotations"])

    (output_dir / "prepare_config.yaml").write_text(
        yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    logging.info("Manifests saved to %s", output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare local dataset manifests without downloading")
    parser.add_argument("--config", type=Path, default=OWN_ROOT / "configs/ami.yaml")
    args = parser.parse_args()
    main(args.config)
