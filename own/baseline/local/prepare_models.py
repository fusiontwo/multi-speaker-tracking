"""Restore clean, pinned upstream checkouts separately from the patched runtime."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile


BASE = Path(__file__).resolve().parents[1]
ASSETS = BASE / ".artifacts"


def git(repo, *args, capture=False):
    result = subprocess.run(["git", "-C", str(repo), *map(str, args)], check=True,
                            text=True, stdout=subprocess.PIPE if capture else None)
    return result.stdout.strip() if capture else None


def checkout(dest, cached, url, revision):
    if dest.exists():
        if git(dest, "rev-parse", "HEAD", capture=True) != revision:
            raise ValueError(f"Existing checkout has a different revision: {dest}")
        if git(dest, "status", "--porcelain", capture=True):
            raise ValueError(f"Existing checkout has local changes: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / "checkout"
        work.mkdir()
        git(work, "init", "-q")
        git(work, "remote", "add", "origin", url)
        source = cached.resolve() if (cached / ".git").exists() else url
        git(work, "fetch", "-q", "--no-tags", "--depth=1", source, revision)
        git(work, "-c", "advice.detachedHead=false", "checkout", "-q", "--detach", revision)
        work.rename(dest)


def submodules(dest, cached):
    config = dest / ".gitmodules"
    if not config.is_file():
        return
    entries = git(dest, "config", "-f", config, "--get-regexp", r"^submodule\..*\.path$", capture=True)
    for line in entries.splitlines():
        key, relative = line.split(None, 1)
        original = cached / relative
        options = []
        if (original / ".git").exists():
            options = ["-c", "protocol.file.allow=always", "-c", f"{key[:-4]}url={original.resolve()}"]
        git(dest, "submodule", "init", "--", relative)
        git(dest, *options, "submodule", "update", "--depth=1", "--", relative)
        git(dest, "submodule", "sync", "--", relative)
        submodules(dest / relative, original)


def check_assets(models, specs, locks):
    releases = json.loads((BASE / "evidence/releases.json").read_text())
    ok = True
    for model in models:
        folder = BASE / "models" / model
        sources = {"source": specs[model]["commit"]}
        if model == "dicow":
            sources["source_pipeline"] = locks["dicow"]["commit"]
        source_ok = True
        for name, revision in sources.items():
            repo = folder / name
            if not (repo / ".git").is_dir():
                source_ok = False
                continue
            source_ok &= git(repo, "rev-parse", "HEAD", capture=True) == revision
            source_ok &= not git(repo, "status", "--porcelain", capture=True)
            modules = subprocess.check_output(["git", "-C", repo, "submodule", "status", "--recursive"], text=True)
            source_ok &= all(line.startswith(" ") for line in modules.splitlines())
        total = passed = 0
        for release in releases:
            group = release["model"]
            owner, variant = {"diarizen-v2": ("diarizen", "v2"), "embedding": ("diarizen", "embedding")}.get(
                group, (group, "release"))
            if owner != model:
                continue
            total += 1
            filename = release["file"]
            if model in {"spatex", "phasecoder"}:
                filename = filename.removeprefix("checkpoints/")
            file = folder / "checkpoints" / variant / filename
            if not file.is_file():
                print(f"  MISSING {file.relative_to(BASE)}")
                continue
            with file.open("rb") as stream:
                matches = hashlib.file_digest(stream, "sha256").hexdigest() == release["sha256"]
            if matches and file.stat().st_size == release["bytes"]:
                passed += 1
            else:
                print(f"  MISMATCH {file.relative_to(BASE)}")
        print(f"{model}: source {'OK' if source_ok else 'MISMATCH'}, release files {passed}/{total}", flush=True)
        ok &= source_ok and passed == total and total > 0
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", help="model IDs, default all")
    parser.add_argument("--check", action="store_true", help="verify commits, submodules and release SHA-256 without writing")
    args = parser.parse_args()
    specs = json.loads((BASE / "evidence/ledgers/official_protocol_manifest.json").read_text())["models"]
    locks = json.loads((BASE / "locks/sources.json").read_text())
    unknown = set(args.models) - specs.keys()
    if unknown:
        parser.error(f"unknown model(s): {sorted(unknown)}")
    models = args.models or sorted(specs)
    if args.check:
        raise SystemExit(0 if check_assets(models, specs, locks) else 1)
    for model in models:
        spec = specs[model]
        dest = BASE / "models" / model
        source = "ts-asr" if model == "dicow" else model
        cache = ASSETS / "src" / source
        checkout(dest / "source", cache, spec["repository"], spec["commit"])
        submodules(dest / "source", cache)
        if model == "dicow":
            pipeline = locks["dicow"]
            checkout(dest / "source_pipeline", ASSETS / "src/dicow", pipeline["url"], pipeline["commit"])
            submodules(dest / "source_pipeline", ASSETS / "src/dicow")
        print(f"{model}: {spec['commit'][:12]}", flush=True)


if __name__ == "__main__":
    main()
