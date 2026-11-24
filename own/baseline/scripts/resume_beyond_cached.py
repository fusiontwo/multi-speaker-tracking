"""Resume a local Beyond DER run using the exact five trainer files recorded by its checkpoint."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from common.file_hash import sha256_file


def run(args):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-sources-only", action="store_true")
    options, _ = parser.parse_known_args(args)
    receipt = options.output / "provenance.json"
    sources = json.loads(receipt.read_text())["source_sha256"]
    module = Path("baselines/beyond_der").resolve()
    paths = [module / name for name in ("train_cached.py", "train.py", "model.py", "data.py", "losses.py")]
    if set(sources) != {str(path) for path in paths}:
        raise ValueError("The original trainer requires its recorded absolute source paths")
    if not options.verify_sources_only and "--resume" not in args:
        raise ValueError("An explicit --resume is required")
    command = [sys.executable, "-u", "-m", "scripts.capped_torch", "-m", "baselines.beyond_der.train_cached", *args]
    if options.verify_sources_only:
        command = [sys.executable, "-c", "import json,sys; from common.file_hash import sha256_file; "
                   "s=json.load(open(sys.argv[1]))['source_sha256']; "
                   "actual={p:sha256_file(p) for p in s}; print(json.dumps(actual)); sys.exit(actual!=s)", str(receipt)]
    if all(sha256_file(path) == sources[str(path)] for path in paths):
        return subprocess.run(command).returncode

    repo = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], text=True).strip())
    relative = [str(path.relative_to(repo)) for path in paths]
    revisions = subprocess.check_output(["git", "-C", str(repo), "log", "--format=%H", "--", *relative], text=True)
    with tempfile.TemporaryDirectory(prefix="beyond-original-trainer-") as workspace:
        snapshot = Path(workspace)
        for revision in revisions.splitlines():
            mounts = []
            for path, filename in zip(paths, relative, strict=True):
                original = snapshot / path.name
                blob = subprocess.run(["git", "-C", str(repo), "show", revision+":"+filename],
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                if blob.returncode:
                    break
                original.write_bytes(blob.stdout)
                if sha256_file(original) != sources[str(path)]:
                    break
                mounts.extend(["--ro-bind", str(original), str(path)])
            else:
                print(json.dumps({"trainer_revision": revision, "provenance_sha256": sha256_file(receipt),
                                  "source_sha256": sources}), flush=True)
                # Keep the original path-based provenance check and load bytecode only from this private directory.
                return subprocess.run(["bwrap", "--die-with-parent", "--bind", "/", "/", "--dev-bind", "/dev", "/dev",
                                       *mounts, "--setenv", "PYTHONPYCACHEPREFIX", str(snapshot/"bytecode"),
                                       "--", *command]).returncode
    raise ValueError("No single Git revision contains all five original trainer hashes")


if __name__ == "__main__":
    raise SystemExit(run(sys.argv[1:]))
