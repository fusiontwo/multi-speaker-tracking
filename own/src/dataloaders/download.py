"""Pinned, resumable dataset downloads with checksums and extraction receipts."""

from concurrent.futures import ThreadPoolExecutor, as_completed
import fnmatch
import hashlib
import json
import logging
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import threading
import time
import zipfile

from .common import write_json

LOG = logging.getLogger(__name__)
GIB = 1024 ** 3
SESSIONS = threading.local()


def download_http(url, destination, entry, *, token=None):
    """Resume an immutable Hub file, validating range offsets and the final digest."""
    import requests
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if verify_file(destination, entry):
        return destination
    part = destination.with_name(destination.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    if offset == entry["size"] and verify_file(part, entry):
        part.replace(destination)
        return destination
    if offset >= entry["size"]:
        part.unlink()
        offset = 0
    headers = {"Accept-Encoding": "identity"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if offset:
        headers["Range"] = f"bytes={offset}-"
    if not hasattr(SESSIONS, "http"):
        SESSIONS.http = requests.Session()
    with SESSIONS.http.get(url, headers=headers, stream=True, timeout=(20, 90)) as response:
        response.raise_for_status()
        if response.status_code == 206:
            if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                raise OSError("Server returned an unexpected byte range")
            mode = "ab" if offset else "wb"
        elif response.status_code == 200:
            mode = "wb"
        else:
            raise OSError(f"Unexpected download status: {response.status_code}")
        with part.open(mode) as stream:
            for chunk in response.iter_content(1024 * 1024):
                stream.write(chunk)
    if not verify_file(part, entry):
        part.unlink(missing_ok=True)
        raise OSError("Downloaded file checksum mismatch")
    part.replace(destination)
    return destination


def check_space(directory, needed, reserve_gib=10):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(directory).free
    if free < needed + reserve_gib * GIB:
        raise OSError(f"Insufficient disk space: need {needed / GIB:.1f} GiB + "
                      f"{reserve_gib} GiB reserve; available {free / GIB:.1f} GiB")


def safe_destination(root, name):
    parts = PurePosixPath(name.replace("\\", "/"))
    if parts.is_absolute() or ".." in parts.parts or "\x00" in name:
        raise ValueError(f"Unsafe archive member: {name}")
    destination = Path(root).joinpath(*parts.parts)
    if not destination.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError(f"Archive member escapes destination: {name}")
    return destination


def verify_file(path, entry):
    path = Path(path)
    if not path.is_file() or path.stat().st_size != entry["size"]:
        return False
    expected = (entry.get("lfs") or {}).get("oid")
    if expected:
        digest = hashlib.sha256()
    else:
        expected = entry.get("oid")
        digest = hashlib.sha1(f"blob {entry['size']}\0".encode())
    if not expected or set(expected) == {"*"}:
        raise ValueError(f"No usable upstream checksum for {entry['path']}; authenticate first")
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def get_inventory(config, refresh=False):
    from huggingface_hub import HfApi, RepoFile
    root = Path(config["data"]["root"])
    spec = config["download"]
    summary_path, inventory_path = root / "remote_inventory_summary.json", root / "remote_inventory.jsonl"
    if not refresh and summary_path.exists() and inventory_path.exists():
        summary = json.loads(summary_path.read_text())
        if (summary["repo_id"], summary["revision"]) == (spec["repo_id"], spec["revision"]):
            with inventory_path.open() as stream:
                cached = [json.loads(line) for line in stream]
            # Gated repositories mask LFS digests until access is approved.
            if not any(set((e.get("lfs") or {}).get("oid", "")) == {"*"} for e in cached):
                return cached
    api = HfApi()
    revision = api.dataset_info(spec["repo_id"], revision=spec["revision"]).sha
    entries = {}
    for prefix in spec.get("prefixes", [""]):
        for item in api.list_repo_tree(spec["repo_id"], path_in_repo=prefix or None,
                                      recursive=True, revision=revision, repo_type="dataset"):
            if isinstance(item, RepoFile):
                entry = {"path": item.path, "size": item.size, "oid": item.blob_id}
                if item.lfs:
                    entry["lfs"] = {"oid": item.lfs.sha256, "size": item.lfs.size}
                entries[item.path] = entry
    root.mkdir(parents=True, exist_ok=True)
    temp = inventory_path.with_suffix(".tmp")
    with temp.open("w") as stream:
        for entry in entries.values():
            stream.write(json.dumps(entry) + "\n")
    temp.replace(inventory_path)
    write_json(summary_path, {"repo_id": spec["repo_id"], "revision": revision,
                             "files": len(entries), "bytes": sum(e["size"] for e in entries.values())})
    return list(entries.values())


def extraction_complete(receipt_path, raw):
    if not receipt_path.exists():
        return False
    receipt = json.loads(receipt_path.read_text())
    for item in receipt.get("members", []):
        path = safe_destination(raw, item["path"])
        if not path.is_file() or path.stat().st_size != item["size"]:
            return False
    return bool(receipt.get("members"))


def extract_archive(archive, destination, *, reserve_gib=10):
    """Reject traversal/links and atomically write each decoded archive member."""
    archive, destination = Path(archive), Path(destination)
    if archive.suffix == ".zip":
        handle = zipfile.ZipFile(archive)
        entries = [(i.filename, i.file_size, i.is_dir(), stat.S_ISLNK(i.external_attr >> 16), i)
                   for i in handle.infolist()]
    elif archive.suffix == ".rar":
        import rarfile
        handle = rarfile.RarFile(archive)
        entries = [(i.filename, i.file_size, i.isdir(), i.is_symlink(), i) for i in handle.infolist()]
    else:
        raise ValueError(f"Unsupported archive: {archive}")
    try:
        for name, size, directory, symlink, item in entries:
            safe_destination(destination, name)
            if symlink:
                raise ValueError(f"Archive symlinks are not supported: {name}")
        check_space(destination, sum(size for _, size, directory, _, _ in entries if not directory), reserve_gib)
        members = []
        for name, size, directory, _, item in entries:
            path = safe_destination(destination, name)
            if directory:
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(path.name + ".extracting")
            with handle.open(item) as source, temp.open("wb") as output:
                shutil.copyfileobj(source, output, length=8 * 1024 * 1024)
            if temp.stat().st_size != size:
                raise OSError(f"Incomplete extracted member: {name}")
            temp.replace(path)
            members.append({"path": str(path.relative_to(destination)), "size": size})
        return members
    finally:
        handle.close()


def download_huggingface(config, *, plan_only=False, refresh=False):
    from huggingface_hub import hf_hub_download, hf_hub_url, get_hf_file_metadata, get_token
    from huggingface_hub.errors import GatedRepoError
    spec = config["download"]
    root, raw = Path(config["data"]["root"]), Path(config["data"]["raw_dir"])
    all_entries = get_inventory(config, refresh=refresh)
    entries = [e for e in all_entries if any(fnmatch.fnmatchcase(e["path"], p) for p in spec.get("include", ["**"]))
               and not any(fnmatch.fnmatchcase(e["path"], p) for p in spec.get("exclude", []))]
    if not entries:
        raise ValueError("Download selection is empty")
    archive_mode = spec.get("extract", False)
    receipts = root / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)

    def receipt_path(entry):
        return receipts / (hashlib.sha256(entry["path"].encode()).hexdigest() + ".json")

    def completed(entry):
        receipt = receipt_path(entry)
        if not receipt.exists():
            return False
        info = json.loads(receipt.read_text())
        if info.get("revision") != spec["revision"]:
            return False
        if "members" in info:
            return extraction_complete(receipt, raw)
        path = raw / entry["path"]
        return path.is_file() and [path.stat().st_size, path.stat().st_mtime_ns] == info.get("stat")

    pending = [e for e in entries if not completed(e)]
    needed = sum(e["size"] for e in pending if not (raw / e["path"]).exists())
    report = {"dataset": config["name"], "repo_id": spec["repo_id"], "revision": spec["revision"],
              "selected_files": len(entries), "selected_bytes": sum(e["size"] for e in entries),
              "pending_files": len(pending), "missing_download_bytes": needed,
              "status": "planned", "excluded_files": len(all_entries) - len(entries)}
    write_json(root / "download_plan.json", report)
    LOG.info("%s: %d files, %.2f GiB selected; %d pending", config["name"], len(entries),
             report["selected_bytes"] / GIB, len(pending))
    if plan_only:
        return report
    write_json(root / "download_status.json", report)
    if not spec.get("enabled", True):
        report["status"] = "disabled_by_config"
        write_json(root / "download_status.json", report)
        raise ValueError(f"{config['name']} download is disabled in its YAML")
    if pending:
        probe = max(pending, key=lambda item: item["size"])
        try:
            get_hf_file_metadata(hf_hub_url(spec["repo_id"], probe["path"], repo_type="dataset",
                                          revision=spec["revision"]))
        except GatedRepoError:
            report["status"] = "blocked_access"
            write_json(root / "download_status.json", report)
            raise ValueError(f"Dataset access approval is required: https://huggingface.co/datasets/{spec['repo_id']}") from None
    check_space(raw, needed, spec.get("reserve_gib", 10))

    def fetch(entry):
        relative = entry["path"]
        is_archive = archive_mode and Path(relative).suffix in (".zip", ".rar")
        path = raw / relative
        for attempt in range(4):
            try:
                if spec.get("transport", "http") == "http":
                    path = download_http(hf_hub_url(spec["repo_id"], relative, repo_type="dataset",
                                         revision=spec["revision"]), path, entry, token=get_token())
                else:
                    path = Path(hf_hub_download(repo_id=spec["repo_id"], filename=relative,
                        repo_type="dataset", revision=spec["revision"], local_dir=raw))
                if not verify_file(path, entry):
                    path.unlink(missing_ok=True)
                    raise OSError(f"Checksum mismatch: {relative}")
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        receipt = {"file": relative, "revision": spec["revision"], "checksum_verified": True}
        if is_archive:
            destination = path.parent if path.suffix == ".rar" else raw
            LOG.info("Extracting %s", relative)
            members = extract_archive(path, destination, reserve_gib=spec.get("reserve_gib", 10))
            receipt["members"] = [{"path": str((destination / m["path"]).relative_to(raw)), "size": m["size"]}
                                  for m in members]
            write_json(receipt_path(entry), receipt)
            if not spec.get("keep_archives", False):
                path.unlink()
        else:
            receipt["stat"] = [path.stat().st_size, path.stat().st_mtime_ns]
            write_json(receipt_path(entry), receipt)
        return entry["size"]

    done, total_bytes = len(entries) - len(pending), 0
    try:
        # Extract archives serially so temporary expansion cannot multiply unexpectedly.
        workers = 1 if archive_mode else spec.get("workers", 8)
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(fetch, entry) for entry in pending]
            for future in as_completed(futures):
                total_bytes += future.result()
                done += 1
                if done % 25 == 0 or archive_mode or done == len(entries):
                    LOG.info("%s: %d/%d verified files (%.2f GiB this run)", config["name"], done,
                             len(entries), total_bytes / GIB)
                    write_json(root / "download_status.json", {**report, "status": "running", "verified_files": done})
    except Exception as exc:
        write_json(root / "download_status.json", {**report, "status": "failed", "verified_files": done,
                   "error_type": type(exc).__name__})
        raise
    report.update(status="complete", verified_files=len(entries), pending_files=0)
    write_json(root / "download_status.json", report)
    return report


def download_libricss(config, *, plan_only=False):
    root, raw = Path(config["data"]["root"]), Path(config["data"]["raw_dir"])
    spec = config["download"]
    source = Path(spec.get("local_source", "/nonexistent"))
    target = raw / "for_release"
    report = {"dataset": "libricss", "status": "planned", "reuse_local": source.is_dir()}
    if plan_only:
        return report
    raw.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        def link_or_copy(src, dst):
            if Path(dst).exists():
                if Path(src).stat().st_size != Path(dst).stat().st_size:
                    raise ValueError(f"Local copy size mismatch: {dst}")
                return dst
            try:
                os.link(src, dst)
            except OSError:
                check_space(raw, Path(src).stat().st_size, spec.get("reserve_gib", 10))
                shutil.copy2(src, dst)
            return dst
        shutil.copytree(source, target, copy_function=link_or_copy, dirs_exist_ok=True)
        report["method"] = "local hardlinks where supported; treat original waveforms as read-only"
    elif not target.is_dir():
        import gdown
        archive = root / "for_release.zip"
        check_space(root, 30 * GIB, spec.get("reserve_gib", 10))
        gdown.download(id=spec["file_id"], output=str(archive), resume=True)
        members = extract_archive(archive, raw, reserve_gib=spec.get("reserve_gib", 10))
        write_json(root / "extraction_receipt.json", {"members": members})
        archive.unlink()
        report["method"] = "official Google Drive archive; ZIP CRC verified on extraction"
    from .libricss import prepare
    summary = prepare(config)
    report.update(status="complete", preparation=summary)
    write_json(root / "download_status.json", report)
    return report


def download_dataset(config, *, plan_only=False, refresh=False):
    if config["download"]["provider"] == "gdrive":
        return download_libricss(config, plan_only=plan_only)
    return download_huggingface(config, plan_only=plan_only, refresh=refresh)
