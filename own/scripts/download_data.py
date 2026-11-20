"""Download selected public datasets; REALMAN remains disabled in its YAML."""

import argparse
import fcntl
import importlib
import logging
import os
from pathlib import Path
import sys

OWN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(OWN_ROOT))
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from src.dataloaders.common import load_config, write_json, validate_prepared
from src.dataloaders.download import download_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--all", action="store_true", help="Process all enabled dataset configs")
    parser.add_argument("--plan", action="store_true", help="List size/access metadata without downloading")
    parser.add_argument("--refresh", action="store_true", help="Refresh remote file inventories")
    parser.add_argument("--prepare", action="store_true", help="After downloading, prepare manifests and verify real windows")
    args = parser.parse_args()
    if bool(args.config) == bool(args.all):
        parser.error("Choose exactly one of --config or --all")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    paths = [args.config] if args.config else [OWN_ROOT / f"configs/{name}.yaml"
                                              for name in ("libricss", "notsofar", "realman", "mcorec")]
    errors = []
    for path in paths:
        config = load_config(path)
        if not config["download"].get("enabled", True) and not args.plan:
            logging.info("%s: disabled by config; skipped", config["name"])
            continue
        root = Path(config["data"]["root"])
        root.mkdir(parents=True, exist_ok=True)
        lock = None
        try:
            if not args.plan:
                lock = (root / ".download.lock").open("a")
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    lock.close()
                    lock = None
                    raise ValueError(f"A download/setup process is already running for {config['name']}") from None
                if args.prepare:
                    write_json(root / "setup_status.json", {"dataset": config["name"], "status": "downloading"})
            report = download_dataset(config, plan_only=args.plan, refresh=args.refresh)
            logging.info("%s: %s", config["name"], report)
            if args.prepare and not args.plan:
                state = Path(config["data"]["root"]) / "setup_status.json"
                write_json(state, {"dataset": config["name"], "status": "preparing"})
                module = importlib.import_module(f"src.dataloaders.{config['name']}")
                summary = module.prepare(config)
                validation = validate_prepared(config)
                write_json(state, {"dataset": config["name"], "status": "complete",
                                  "preparation": summary, "validation": validation})
                logging.info("%s: download, preparation and real-audio validation complete", config["name"])
        except Exception as exc:
            # Avoid logging signed download URLs or authorization headers.
            logging.error("%s failed: %s", config["name"], type(exc).__name__)
            if isinstance(exc, (ValueError, FileNotFoundError)):
                logging.error("%s", exc)
            errors.append(config["name"])
            if args.prepare and not args.plan and lock is not None:
                write_json(Path(config["data"]["root"]) / "setup_status.json",
                           {"dataset": config["name"], "status": "failed", "error_type": type(exc).__name__})
        finally:
            if lock is not None:
                lock.close()
    if errors:
        raise SystemExit("Failed datasets: " + ", ".join(errors))


if __name__ == "__main__":
    main()
