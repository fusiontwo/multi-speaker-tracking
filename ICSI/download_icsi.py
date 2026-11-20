#!/usr/bin/env python3
"""Download every signal and annotation offered by the official ICSI page.

Requires Python 3.9+ and curl. Run again to resume, or use --verify for an
offline size/SHA-256/format check. Original server scripts are parsed, never run.
"""

import argparse
import concurrent.futures
import datetime
import fcntl
import hashlib
import json
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.parse
import zipfile
from collections import Counter
from pathlib import Path

SOURCE = "https://groups.inf.ed.ac.uk/ami/icsi/download/"
ESTIMATE = "https://homepages.inf.ed.ac.uk/cgi/simonk/ICSI/estimate.cgi"
CURL = ["curl", "--fail", "--silent", "--show-error", "--location",
        "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "90"]


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def save_json(path, data):
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    temp.replace(path)


def fetch(url, path, data=None):
    if path.exists():
        return path.read_text()
    cmd = CURL + ["--max-time", "120", "--retry", "20", "--retry-all-errors",
                  "--retry-delay", "3", "--output", str(path) + ".tmp"]
    if data is not None:
        cmd += ["--data-binary", data]
    subprocess.run(cmd + [url], check=True)
    Path(str(path) + ".tmp").replace(path)
    return path.read_text()


def discover(root):
    cache = root / ".download"
    page = fetch(SOURCE, cache / "source.html")
    sessions = re.findall(r"<option\s+value=['\"]([A-Za-z]+\d+)['\"]", page, re.I)
    media = re.findall(r"name=['\"]mediaType['\"]\s+value=['\"]([^'\"]+)", page)
    if not sessions or not media:
        raise RuntimeError("Could not find sessions/media on the download page")
    data = urllib.parse.urlencode([("sessionID", s) for s in sessions] +
                                 [("mediaType", m) for m in media] + [("detailed", "no")])
    (cache / "request.txt").write_text(data)
    estimate = fetch(ESTIMATE, cache / "estimate.html", data)
    script_url = re.search(r'href="([^"]+\.wget\.sh)"', estimate).group(1)
    script = fetch(script_url, cache / "official.wget.sh")
    entries = []
    for line in script.splitlines():
        args = shlex.split(line)
        if not args or args[0] != "wget":
            continue
        url = args[-1].replace("/ami//", "/ami/")
        name = Path(urllib.parse.urlsplit(url).path).name
        if name.endswith(".manifest.txt"):
            fetch(url, cache / "official.manifest.txt")
            continue
        directory = args[args.index("-P") + 1] if "-P" in args else ""
        relative = (Path(directory) / name).as_posix()
        if name == "CCBY4.0.txt":
            url = "https://groups.inf.ed.ac.uk/ami/download/CCBY4.0.txt"
        entries.append({"path": relative, "url": url})
    for url in re.findall(r'href=[\'"]([^\'"]+\.zip)[\'"]', page):
        entries.append({"path": "annotations/" + Path(url).name,
                        "url": urllib.parse.urljoin(SOURCE, url)})
    paths = [x["path"] for x in entries]
    if len(paths) != len(set(paths)):
        raise RuntimeError("Duplicate output paths in server listing")
    listed_sessions = {Path(x["path"]).parent.name for x in entries
                       if x["path"].endswith(".wav")}
    if listed_sessions != set(sessions):
        raise RuntimeError("Server script does not cover every selected meeting")
    # Fetch small annotations first, then audio in the official order.
    entries.sort(key=lambda x: not x["path"].endswith((".zip", ".txt")))
    result = {"source": SOURCE, "created_at": now(), "meetings": sessions,
              "media_types": media, "files": entries}
    save_json(root / "download_manifest.json", result)
    return result


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def check_format(path, suffix):
    with path.open("rb") as stream:
        header = stream.read(1024)
    if suffix == ".sph" and not header.startswith(b"NIST_1A\n"):
        raise ValueError("Not a NIST SPHERE file")
    if suffix == ".wav" and not (header[:4] in (b"RIFF", b"RF64") and header[8:12] == b"WAVE"):
        raise ValueError("Not a WAV file")
    if suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError("ZIP CRC failure: " + bad)
    if suffix == ".txt" and b"Creative Commons" not in path.read_bytes():
        raise ValueError("License text is not the expected format")


def response_info(headers):
    responses = re.split(r"(?m)^HTTP/", headers)
    last = responses[-1]
    status = int(last.split()[1])
    ranges = re.findall(r"(?im)^content-range:\s*bytes\s+[^/]+/(\d+)", last)
    lengths = re.findall(r"(?im)^content-length:\s*(\d+)", last)
    total = int(ranges[-1]) if ranges else int(lengths[-1]) if lengths else None
    return status, total


def download_one(root, entry, previous):
    name = entry["path"]
    path = root / name
    if previous and path.is_file() and path.stat().st_size == previous["size"]:
        if digest(path) == previous["sha256"]:
            return previous
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    header_path = root / ".download" / "headers" / (name.replace("/", "__") + ".txt")
    last_error = ""
    for attempt in range(1, 21):
        if shutil.disk_usage(root).free < 2 * 1024**3:
            raise RuntimeError("Less than 2 GiB free; refusing to fill the disk")
        result = subprocess.run(CURL + ["--max-time", "1800", "--continue-at", "-",
                                "--dump-header", str(header_path), "--output", str(part),
                                entry["url"]], capture_output=True, text=True)
        try:
            status, expected = response_info(header_path.read_text())
            size = part.stat().st_size if part.exists() else 0
            # Some servers omit Content-Range on HTTP 416. Recover the size
            # with HEAD instead of endlessly retrying an oversized partial.
            if status == 416 and expected is None:
                head = subprocess.run(CURL + ["--head", "--max-time", "60", entry["url"]],
                                      capture_output=True, text=True)
                if head.returncode == 0:
                    head_status, head_size = response_info(head.stdout)
                    if head_status == 200:
                        expected = head_size
            if expected is not None and status in (200, 206, 416) and size > expected:
                invalid = root / ".download" / "quarantine" / (
                    name.replace("/", "__") + f".{time.time_ns()}.invalid")
                invalid.parent.mkdir(parents=True, exist_ok=True)
                part.replace(invalid)
                print(f"RESTART {name}: partial size {size} exceeds remote size {expected}; "
                      f"preserved at {invalid.name}", flush=True)
                continue
            if (result.returncode == 0 or status == 416) and expected is not None and size == expected:
                check_format(part, path.suffix)
                sha = digest(part)
                part.replace(path)
                return {"size": size, "sha256": sha, "url": entry["url"], "checked_at": now()}
            last_error = result.stderr.strip() or f"HTTP {status}: local {size}, expected {expected}"
        except (OSError, ValueError, IndexError, zipfile.BadZipFile) as exc:
            last_error = str(exc)
        if attempt < 20:
            print(f"RETRY {name} ({attempt}/20): {last_error}", flush=True)
            time.sleep(min(attempt * 2, 15))
    raise RuntimeError(last_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--discover-only", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Offline validation, no downloads")
    parser.add_argument("--status", action="store_true", help="Show current progress without taking the download lock")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    root = args.output.resolve()
    cache = root / ".download"
    if args.status:
        manifest = json.loads((root / "download_manifest.json").read_text())
        state_file = cache / "completed.json"
        state = json.loads(state_file.read_text()) if state_file.exists() else {}
        entries = manifest["files"]
        complete = [e for e in entries if e["path"] in state and
                    (root / e["path"]).is_file() and
                    (root / e["path"]).stat().st_size == state[e["path"]]["size"]]
        partial = sum(p.stat().st_size for p in root.rglob("*.part") if p.exists())
        print(json.dumps({"expected_files": len(entries), "completed_files": len(complete),
                          "completed_bytes": sum(state[e["path"]]["size"] for e in complete),
                          "partial_bytes": partial,
                          "remaining_files": len(entries) - len(complete)}, indent=2))
        return 0
    (cache / "headers").mkdir(parents=True, exist_ok=True)
    lock = (cache / "download.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        parser.error("Another downloader is already running in this directory")
    if not args.verify and not shutil.which("curl"):
        parser.error("curl is required")
    manifest_path = root / "download_manifest.json"
    if args.verify and not manifest_path.exists():
        parser.error("download_manifest.json is missing; run the downloader first")
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else discover(root)
    entries = manifest["files"]
    for entry in entries:
        if not (root / entry["path"]).resolve().is_relative_to(root):
            raise ValueError("Output path escapes the dataset directory")
    print(f"{len(manifest['meetings'])} meetings; {len(entries)} files; "
          f"{dict(Counter(Path(e['path']).suffix for e in entries))}", flush=True)
    if args.discover_only:
        return 0
    state_path = cache / "completed.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    started = now()
    failures = []
    completed = {}
    if args.verify:
        for entry in entries:
            name = entry["path"]
            path = root / name
            try:
                record = state[name]
                if path.stat().st_size != record["size"] or digest(path) != record["sha256"]:
                    raise ValueError("Size or SHA-256 mismatch")
                check_format(path, path.suffix)
                completed[name] = record
            except Exception as exc:
                failures.append({"path": name, "error": str(exc)})
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pending = {pool.submit(download_one, root, e, state.get(e["path"])): e for e in entries}
            for future in concurrent.futures.as_completed(pending):
                name = pending[future]["path"]
                try:
                    record = future.result()
                    state[name] = completed[name] = record
                    save_json(state_path, state)
                    print(f"OK {len(completed)}/{len(entries)} {name} ({record['size']} bytes)", flush=True)
                except Exception as exc:
                    failures.append({"path": name, "error": str(exc)})
                    print(f"FAILED {name}: {exc}", flush=True)
    report = {"source": SOURCE, "started_at": started, "finished_at": now(),
              "mode": "verify" if args.verify else "download", "expected_files": len(entries),
              "completed_files": len(completed), "meetings": len(manifest["meetings"]),
              "total_bytes": sum(x["size"] for x in completed.values()), "failures": failures,
              "complete": len(completed) == len(entries) and not failures}
    report_name = "verification_report.json" if args.verify else "download_report.json"
    save_json(root / report_name, report)
    if report["complete"]:
        (root / "SHA256SUMS").write_text("".join(f"{completed[n]['sha256']}  {n}\n" for n in sorted(completed)))
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
