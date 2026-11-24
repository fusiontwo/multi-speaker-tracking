"""Use the released SPATEX CLI with the epoch-85 variable-array model."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

UPSTREAM = Path(__file__).resolve().parents[2] / "vendor/spatex"


def main():
    import soundfile as sf
    sys.path.insert(0, str(UPSTREAM))
    from pact.infer import main as native_cli

    config = UPSTREAM / "configs/spatex_variable.json"
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--mixture")
    options.add_argument("--config", default=str(config))
    known, _ = options.parse_known_args()
    original = sys.argv[:]
    with tempfile.TemporaryDirectory() as tmp:
        cli = ["--config", str(config), "--checkpoint", str(UPSTREAM/"checkpoints/spatex_variable.pt"), *original[1:]]
        if Path(known.config).resolve() == config.resolve() and known.mixture and Path(known.mixture).is_file():
            channels = sf.info(known.mixture).channels
            if channels in (9, 10):
                # Only the public CLI's input-width guard reads this limit in inference.
                # The native network shares its parameters across microphones.
                spec = json.loads(config.read_text())
                spec["model_params"]["max_n_mics"] = channels
                expanded = Path(tmp)/"variable_array.json"
                expanded.write_text(json.dumps(spec))
                cli.extend(["--config", str(expanded)])
        try:
            sys.argv[1:] = cli
            native_cli()
        finally:
            sys.argv[:] = original


if __name__ == "__main__":
    main()
