#!/usr/bin/env python3
"""Local research workflow: user commands -> DVC artifacts -> Git records.

The runner is standard-library only; DVC is invoked in the workflow venv.
It never checks out a branch, stages files, or commits the user's worktree.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import fcntl
import hashlib
import html
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import uuid


FORMAT = {"kind": "research-workflow", "version": 1}
TERMINAL = {"succeeded", "failed", "interrupted"}
ID_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}$")
MAX_METADATA = 1024 * 1024


class WorkflowError(Exception):
    pass


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def json_text(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"


def atomic_write(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def digest(value):
    return hashlib.sha256(value).hexdigest()


def call(argv, *, cwd=None, env=None, input=None, check=True, timeout=120):
    try:
        result = subprocess.run(
            [str(a) for a in argv], cwd=cwd, env=env, input=input,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise WorkflowError(f"Cannot execute {argv[0]}: {exc}") from exc
    if check and result.returncode:
        detail = (result.stderr or result.stdout).decode(errors="replace")[-4000:]
        raise WorkflowError(f"{argv[0]} {argv[1]} failed ({result.returncode}): {detail.strip()}")
    return result


def text_call(argv, **kwargs):
    return call(argv, **kwargs).stdout.decode().strip()


def proc_identity(pid):
    try:
        # /proc/PID/stat field 22, after the parenthesized process name.
        tail = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        if tail[0] == "Z":
            return None
        boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        return f"{boot}:{tail[19]}"
    except (OSError, IndexError):
        return None


def safe_id(value):
    if not ID_PATTERN.fullmatch(value):
        raise WorkflowError(f"Invalid run ID: {value!r}")
    return value


class Workspace:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.infra = self.root / "auto_infra"
        self.state = self.infra / ".workflow"
        self.repo = Path(text_call(["git", "rev-parse", "--show-toplevel"], cwd=self.root))
        self.git_env = os.environ | {"GIT_TERMINAL_PROMPT": "0", "GIT_OPTIONAL_LOCKS": "0"}

    def git(self, *args, **kwargs):
        return call(["git", "-C", self.repo, *args], env=kwargs.pop("env", self.git_env), **kwargs)

    def git_text(self, *args, **kwargs):
        return self.git(*args, **kwargs).stdout.decode().strip()

    def dvc(self, *args, cwd=None, **kwargs):
        return call([sys.executable, "-m", "dvc", *args], cwd=cwd or self.state,
                    env=os.environ | {"DVC_NO_ANALYTICS": "1", "DVC_CHECK_UPDATE": "0"},
                    timeout=3600, **kwargs)

    @contextlib.contextmanager
    def lock(self, name, blocking=True):
        folder = self.state / "locks"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / name).open("a") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
            except BlockingIOError as exc:
                raise WorkflowError(f"Another {name} operation is running; retry shortly.") from exc
            yield

    def settings(self):
        path = self.state / "settings.json"
        if not path.exists():
            raise WorkflowError("Run auto_infra/scripts/setup-workflow.sh first.")
        return read_json(path)

    def run_dir(self, run_id):
        return self.state / "runs" / safe_id(run_id)

    def manifest(self, run_id):
        return read_json(self.run_dir(run_id) / "manifest.json")

    def save(self, manifest):
        atomic_write(self.run_dir(manifest["run_id"]) / "manifest.json", json_text(manifest))

    def initialize(self, storage, remote, branch, min_free_gb):
        if branch in {"main", "master", self.git_text("branch", "--show-current")}:
            raise WorkflowError("Use a dedicated records branch, e.g. experiment-records.")
        self.git("check-ref-format", "--branch", branch)
        self.git("remote", "get-url", remote)
        if min_free_gb < 0:
            raise WorkflowError("min-free-gb must be nonnegative.")
        if "://" in storage and not storage.startswith("ssh://"):
            raise WorkflowError("This setup supports a local path or ssh:// storage.")
        if not storage.startswith("ssh://"):
            target = Path(storage).expanduser().resolve()
            if target.is_relative_to(self.root):
                raise WorkflowError("Choose a storage directory outside workspace/.")
            target.mkdir(parents=True, exist_ok=True)
            marker = target / ".research-workflow-store"
            if not marker.exists():
                atomic_write(marker, json_text(FORMAT))
            storage = str(target)
        self.state.mkdir(parents=True, exist_ok=True)
        if not (self.state / ".dvc").exists():
            self.dvc("init", "--no-scm", "-q")
        self.dvc("config", "cache.type", "reflink,copy")
        self.dvc("remote", "add", "--local", "-f", "-d", "archive", storage)
        previous = read_json(self.state / "settings.json") if (self.state / "settings.json").exists() else {}
        settings = {"storage": storage, "git_remote": remote, "records_branch": branch,
                    "min_free_gb": min_free_gb, "created_at": previous.get("created_at", now())}
        atomic_write(self.state / "settings.json", json_text(settings))
        print(f"Storage: {storage}\nGit records: {remote}/{branch}")

    def storage_ready(self):
        settings = self.settings()
        if not settings["storage"].startswith("ssh://"):
            path = Path(settings["storage"])
            if not (path / ".research-workflow-store").is_file():
                raise WorkflowError("Storage is missing or not mounted (store marker not found).")
        return settings

    def spec(self, path):
        path = (self.root / path).resolve()
        if not path.is_relative_to(self.root):
            raise WorkflowError("Workflow TOML must be inside workspace/.")
        value = tomllib.loads(path.read_text())
        for key in ("name", "purpose", "data_version", "metric_version"):
            if not isinstance(value.get(key), str) or not value[key].strip():
                raise WorkflowError(f"Workflow must set {key}.")
            if "REPLACE_WITH" in value[key]:
                raise WorkflowError(f"Replace the example value for {key}.")
        if not isinstance(value.get("expect_metrics", True), bool):
            raise WorkflowError("expect_metrics must be a boolean.")
        names = set()
        if not value.get("steps"):
            raise WorkflowError("At least one [[steps]] block is required.")
        for step in value["steps"]:
            name = safe_id(step.get("name", ""))
            if name in names:
                raise WorkflowError(f"Duplicate step: {name}")
            names.add(name)
            command = step.get("command")
            if not isinstance(command, list) or not command or not all(isinstance(a, str) for a in command):
                raise WorkflowError(f"{name}: command must be a nonempty array of strings.")
        for key in ("inputs", "code_paths", "required_outputs", "tags"):
            if not isinstance(value.get(key, []), list) or not all(isinstance(a, str) for a in value.get(key, [])):
                raise WorkflowError(f"{key} must be an array of strings.")
        for output in value.get("required_outputs", []):
            if Path(output).is_absolute() or ".." in Path(output).parts or not output:
                raise WorkflowError("required_outputs paths must stay inside artifacts/.")
        if "seed" in value and (not isinstance(value["seed"], int) or isinstance(value["seed"], bool)):
            raise WorkflowError("seed must be an integer.")
        return path, value

    def source(self, spec_path, spec):
        scopes = {self.infra, spec_path}
        for relative in spec.get("code_paths", ["."]) + spec.get("inputs", []):
            path = (self.root / relative).resolve()
            if not path.exists() or not path.is_relative_to(self.repo):
                raise WorkflowError(f"Source/input path must exist inside this Git repo: {relative}")
            scopes.add(path)
        paths = [str(p.relative_to(self.repo)) or "." for p in sorted(scopes)]
        dirty = self.git_text("status", "--porcelain", "--untracked-files=all", "--", *paths)
        if dirty:
            raise WorkflowError("Commit the workflow and declared source/config files before running:\n" + dirty[:3000])
        self.git("ls-files", "--error-unmatch", "--", spec_path.relative_to(self.repo))
        for relative in spec.get("inputs", []):
            path = (self.root / relative).resolve()
            self.git("ls-files", "--error-unmatch", "--", path.relative_to(self.repo))
            if not path.is_file() or path.stat().st_size > MAX_METADATA:
                raise WorkflowError(f"inputs must be small config/lock files (<=1 MiB): {relative}")
        return {"commit": self.git_text("rev-parse", "HEAD"), "scope": paths,
                "workspace": str(self.root.relative_to(self.repo)) or "."}

    def execute(self, spec_path, parent=None, no_sync=False):
        settings = self.storage_ready()
        spec_path, spec = self.spec(spec_path)
        source = self.source(spec_path, spec)
        free = shutil.disk_usage(self.root).free / 2**30
        if free < settings["min_free_gb"]:
            raise WorkflowError(f"Only {free:.1f} GiB free; minimum is {settings['min_free_gb']} GiB.")
        parent_path = None
        if parent:
            parent_path = self.state / "restored" / safe_id(parent) / "artifacts"
            if not parent_path.is_dir():
                raise WorkflowError(f"Restore parent first: auto_infra/scripts/exp restore {parent}")
        if not parent and any("{parent_artifacts}" in arg for step in spec["steps"] for arg in step["command"]):
            raise WorkflowError("This workflow requires --parent RUN_ID.")
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", spec["name"]).strip("-")[:45] or "run"
        run_id = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + slug + "-" + uuid.uuid4().hex[:8]
        folder = self.run_dir(run_id)
        artifacts = folder / "artifacts"
        (artifacts / "logs").mkdir(parents=True)
        (artifacts / "configs").mkdir()
        shutil.copyfile(spec_path, artifacts / "workflow.toml")
        input_info = []
        for index, relative in enumerate(spec.get("inputs", [])):
            path = (self.root / relative).resolve()
            destination = artifacts / "configs" / f"{index:03d}-{path.name}"
            shutil.copyfile(path, destination)
            input_info.append({"path": relative, "stored": str(destination.relative_to(artifacts)),
                               "sha256": digest(path.read_bytes())})
        manifest = {"format_version": 1, "run_id": run_id, "name": spec["name"], "purpose": spec["purpose"],
                    "data_version": spec["data_version"], "metric_version": spec["metric_version"],
                    "seed": spec.get("seed"), "tags": spec.get("tags", []), "parent_run_id": parent,
                    "source": source, "spec": spec, "config_files": input_info,
                    "started_at": now(), "heartbeat_at": now(), "finished_at": None,
                    "host": socket.gethostname(), "pid": os.getpid(), "process_identity": proc_identity(os.getpid()),
                    "status": "running", "steps": [], "metrics": {}, "artifact_state": "writing",
                    "environment": {"workflow_python": sys.version.split()[0], "platform": sys.platform,
                                    "command_python": shutil.which("python"),
                                    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}}
        self.save(manifest)
        atomic_write(folder / "notes.md", f"# {spec['name']}\n\n목적: {spec['purpose']}\n\n## 결과 해석\n\n## 다음 실험\n")
        print(f"RUN_ID={run_id}\nARTIFACTS={artifacts}", flush=True)
        replacements = {"{run_id}": run_id, "{run_dir}": str(folder), "{artifacts}": str(artifacts),
                        "{metrics}": str(artifacts / "metrics.json"), "{workspace}": str(self.root),
                        "{parent_artifacts}": str(parent_path or "")}
        env = os.environ | {"EXP_RUN_ID": run_id, "EXP_RUN_DIR": str(folder),
                            "EXP_ARTIFACT_DIR": str(artifacts), "EXP_METRICS_PATH": str(artifacts / "metrics.json"),
                            "EXP_PARENT_RUN_ID": parent or "", "PYTHONUNBUFFERED": "1"}
        exit_code, child, interrupted_at = 0, None, None

        def interrupt(signum, frame):
            nonlocal interrupted_at
            if interrupted_at is None:
                interrupted_at = time.monotonic()
            if child is not None and child.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)

        old_handlers = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
        try:
            for step in spec["steps"]:
                if interrupted_at is not None:
                    break
                command = list(step["command"])
                for token, replacement in replacements.items():
                    command = [arg.replace(token, replacement) for arg in command]
                record = {"name": step["name"], "command": command, "status": "running", "started_at": now()}
                manifest["steps"].append(record)
                self.save(manifest)
                print(f"[{step['name']}] starting", flush=True)
                with (artifacts / "logs" / f"{step['name']}.log").open("wb") as log:
                    child = subprocess.Popen(command, cwd=self.root, env=env, stdin=subprocess.DEVNULL,
                                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
                    manifest["child_pid"] = child.pid
                    manifest["child_identity"] = proc_identity(child.pid)
                    self.save(manifest)

                    def tee(pipe):
                        while chunk := pipe.read1(65536):
                            log.write(chunk)
                            log.flush()
                            try:
                                sys.stdout.buffer.write(chunk)
                                sys.stdout.buffer.flush()
                            except (BrokenPipeError, AttributeError):
                                pass

                    thread = threading.Thread(target=tee, args=(child.stdout,), daemon=True)
                    thread.start()
                    last_heartbeat = time.monotonic()
                    while child.poll() is None:
                        if interrupted_at is not None and time.monotonic() - interrupted_at > 15:
                            with contextlib.suppress(ProcessLookupError):
                                os.killpg(child.pid, signal.SIGKILL)
                        if time.monotonic() - last_heartbeat > 5:
                            manifest["heartbeat_at"] = now()
                            self.save(manifest)
                            last_heartbeat = time.monotonic()
                        time.sleep(0.2)
                    thread.join(timeout=5)
                    if thread.is_alive():
                        with contextlib.suppress(ProcessLookupError):
                            os.killpg(child.pid, signal.SIGKILL)
                        thread.join(timeout=5)
                    exit_code = child.returncode
                    child.stdout.close()
                record.update(status="succeeded" if exit_code == 0 else "failed", exit_code=exit_code, finished_at=now())
                self.save(manifest)
                if exit_code:
                    break
            manifest["status"] = "interrupted" if interrupted_at is not None else ("succeeded" if exit_code == 0 else "failed")
        except Exception as exc:
            manifest["status"] = "failed"
            manifest["error"] = str(exc)
            exit_code = 1
            if child is not None and child.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)
            for step in manifest["steps"]:
                if step["status"] == "running":
                    step.update(status=manifest["status"], finished_at=now())
            manifest["finished_at"] = now()
            manifest["heartbeat_at"] = now()
            manifest["exit_code"] = 130 if interrupted_at is not None else (exit_code if exit_code >= 0 else 128 - exit_code)
            self.save(manifest)
        self.finalize(manifest)
        print(f"{run_id}: {manifest['status']}", flush=True)
        for error in manifest.get("validation_errors", []):
            print(f"Validation: {error}", file=sys.stderr)
        archive_failed = False
        if not no_sync:
            try:
                self.sync()
            except WorkflowError as exc:
                archive_failed = True
                print(f"Archive pending: {exc}\nRetry: auto_infra/scripts/exp sync", file=sys.stderr)
        return manifest["exit_code"] or (3 if archive_failed else 0)

    def finalize(self, manifest):
        folder = self.run_dir(manifest["run_id"])
        if (folder / "artifacts.dvc").exists() and manifest.get("artifact_pointer_sha256"):
            # A completed artifact is immutable. Never silently re-version it.
            return
        if manifest["status"] not in TERMINAL:
            raise WorkflowError("Cannot finalize an active run.")
        errors = []
        spec = manifest["spec"]
        artifacts = folder / "artifacts"
        metrics = artifacts / "metrics.json"
        if metrics.exists():
            try:
                if metrics.stat().st_size > MAX_METADATA:
                    raise ValueError("metrics.json exceeds 1 MiB")
                values = read_json(metrics)
                if not isinstance(values, dict) or not all(
                    isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                    for k, v in values.items()
                ):
                    raise ValueError("Expected a flat JSON object of finite numeric metrics")
                manifest["metrics"] = values
            except (ValueError, OSError) as exc:
                errors.append(f"Invalid metrics.json: {exc}")
        elif spec.get("expect_metrics", True) and manifest["status"] == "succeeded":
            errors.append("Expected artifacts/metrics.json, but the command did not create it")
        if manifest["status"] == "succeeded":
            for relative in spec.get("required_outputs", []):
                if not (artifacts / relative).exists():
                    errors.append(f"Missing required output: {relative}")
            try:
                current = self.git_text("rev-parse", "HEAD")
                dirty = self.git_text("status", "--porcelain", "--untracked-files=all", "--", *manifest["source"]["scope"])
                if current != manifest["source"]["commit"] or dirty:
                    errors.append("Declared source changed during execution; use a separate Git worktree for concurrent edits")
            except WorkflowError as exc:
                errors.append(str(exc))
        if errors:
            manifest["validation_errors"] = errors
            if manifest["status"] == "succeeded":
                manifest["status"], manifest["exit_code"] = "failed", 65
        self.save(manifest)
        for path in artifacts.rglob("*"):
            if path.is_symlink():
                raise WorkflowError(f"Artifact symlinks are not supported; use actual files: {path}")
        with self.lock("dvc"):
            self.dvc("add", "--no-relink", str(artifacts.relative_to(self.state)), "-q")
        manifest["artifact_state"] = "cached"
        manifest["artifact_pointer_sha256"] = digest((folder / "artifacts.dvc").read_bytes())
        self.save(manifest)

    def recover(self):
        for path in sorted((self.state / "runs").glob("*/manifest.json")):
            manifest = read_json(path)
            if manifest["status"] != "running" or manifest["host"] != socket.gethostname():
                continue
            owner = proc_identity(manifest["pid"])
            child = proc_identity(manifest.get("child_pid", -1))
            if (owner and owner == manifest["process_identity"]) or (child and child == manifest.get("child_identity")):
                continue
            manifest.update(status="interrupted", exit_code=137, finished_at=now(),
                            error="Runner and child are no longer alive; recovered by sync")
            for step in manifest["steps"]:
                if step["status"] == "running":
                    step.update(status="interrupted", finished_at=now())
            self.save(manifest)
            self.finalize(manifest)
            print(f"Recovered interrupted run: {manifest['run_id']}")

    def local_files(self, run_id):
        folder = self.run_dir(run_id)
        result = {}
        for name in ("manifest.json", "notes.md", "artifacts.dvc"):
            path = folder / name
            if path.exists():
                if path.stat().st_size > MAX_METADATA:
                    raise WorkflowError(f"Metadata exceeds 1 MiB: {path}")
                result[f"runs/{run_id}/{name}"] = path.read_bytes()
        return result

    def files_digest(self, files):
        return digest(b"".join(k.encode() + b"\0" + v + b"\0" for k, v in sorted(files.items())))

    def fetch_records(self, settings):
        remote, branch = settings["git_remote"], settings["records_branch"]
        ref = f"refs/heads/{branch}"
        result = self.git("ls-remote", "--exit-code", "--heads", remote, ref, check=False)
        if result.returncode == 2:
            return None
        if result.returncode:
            raise WorkflowError("Cannot reach Git remote: " + result.stderr.decode(errors="replace")[-2000:])
        self.git("fetch", "--no-tags", remote, ref)
        commit = self.git_text("rev-parse", "FETCH_HEAD")
        marker = self.git("show", f"{commit}:ARCHIVE_FORMAT.json", check=False)
        if marker.returncode or json.loads(marker.stdout) != FORMAT:
            raise WorkflowError(f"Refusing to change existing branch {branch}: not a workflow archive.")
        return commit

    def remote_manifests(self, commit):
        if not commit:
            return {}
        result = {}
        paths = self.git_text("ls-tree", "-r", "--name-only", commit, "--", "runs").splitlines()
        for path in paths:
            if re.fullmatch(r"runs/[^/]+/manifest\.json", path):
                value = json.loads(self.git("show", f"{commit}:{path}").stdout)
                result[value["run_id"]] = value
        return result

    def upload(self, manifest):
        if manifest["status"] not in TERMINAL:
            return
        self.finalize(manifest)
        folder = self.run_dir(manifest["run_id"])
        pointer = folder / "artifacts.dvc"
        if digest(pointer.read_bytes()) != manifest.get("artifact_pointer_sha256"):
            raise WorkflowError(f"Artifact pointer was modified: {manifest['run_id']}")
        target = str(pointer.relative_to(self.state))
        with self.lock("dvc"):
            local = json.loads(self.dvc("status", target, "--json").stdout)
            if local:
                raise WorkflowError(f"Archived artifacts changed or are missing: {manifest['run_id']}. Restore them or create a new run.")
            self.dvc("push", target, "-r", "archive", "-q")
            status = json.loads(self.dvc("status", target, "-c", "-r", "archive", "--json").stdout)
            if status:
                raise WorkflowError(f"DVC remote verification failed: {manifest['run_id']}: {status}")
        manifest["artifact_state"] = "uploaded"
        manifest.pop("archive_error", None)
        self.save(manifest)

    def commit_records(self, previous, files):
        # A temporary index protects both staged and unstaged user changes.
        with tempfile.TemporaryDirectory(prefix="git-index-", dir=self.state) as temporary:
            env = self.git_env | {"GIT_INDEX_FILE": str(Path(temporary) / "index")}
            self.git("read-tree", previous or "--empty", env=env)
            for path, data in sorted(files.items()):
                blob = self.git_text("hash-object", "-w", "--stdin", input=data)
                self.git("update-index", "--add", "--cacheinfo", "100644", blob, path, env=env)
            tree = self.git_text("write-tree", env=env)
            if previous and tree == self.git_text("rev-parse", f"{previous}^{{tree}}"):
                return previous
            args = ["commit-tree", tree]
            if previous:
                args += ["-p", previous]
            return self.git_text(*args, input=f"Record research experiments ({now()})\n".encode())

    def sync(self):
        settings = self.storage_ready()
        with self.lock("sync", blocking=False):
            self.recover()
            local = [read_json(p) for p in sorted((self.state / "runs").glob("*/manifest.json"))]
            if not local:
                print("No experiment records to sync.")
                return
            # Verify credentials/connectivity before spending time on uploads.
            previous = self.fetch_records(settings)
            store_key = digest(json_text(settings).encode())
            changed, failures = {}, []
            for manifest in local:
                run_id = manifest["run_id"]
                receipt_path = self.state / "receipts" / f"{run_id}.json"
                receipt = read_json(receipt_path) if receipt_path.exists() else {}
                files = self.local_files(run_id)
                finished_upload = manifest["status"] == "running" or manifest["artifact_state"] == "uploaded"
                if previous and finished_upload and receipt.get("digest") == self.files_digest(files) and receipt.get("store_key") == store_key:
                    continue
                try:
                    self.upload(manifest)
                    changed[run_id] = self.local_files(run_id)
                except WorkflowError as exc:
                    failures.append(str(exc))
                    # Preserve the experiment record even when artifact transfer fails.
                    # A receipt for metadata alone must never suppress the next retry.
                    manifest["archive_error"] = str(exc)
                    manifest["artifact_state"] = "pending"
                    self.save(manifest)
                    changed[run_id] = self.local_files(run_id)
            if changed:
                for attempt in range(3):
                    if attempt:
                        previous = self.fetch_records(settings)
                    all_manifests = self.remote_manifests(previous)
                    files, sources = {}, set()
                    for run_id, run_files in changed.items():
                        incoming = json.loads(run_files[f"runs/{run_id}/manifest.json"])
                        old = all_manifests.get(run_id)
                        if old and old["source"] != incoming["source"]:
                            raise WorkflowError(f"Run ID collision: {run_id}")
                        if old and old["status"] in TERMINAL and incoming["status"] == "running":
                            raise WorkflowError(f"Refusing to overwrite completed run: {run_id}")
                        all_manifests[run_id] = incoming
                        sources.add(incoming["source"]["commit"])
                        files.update(run_files)
                    report, csv_text = render_report(all_manifests.values())
                    files.update({"ARCHIVE_FORMAT.json": json_text(FORMAT).encode(),
                                  "README.md": report.encode(), "results.csv": csv_text.encode(),
                                  ".dvc/config": b"[core]\n    autostage = false\n",
                                  ".dvc/.gitignore": b"/config.local\n/cache\n/tmp\n",
                                  ".gitignore": b"/runs/*/artifacts/\n"})
                    commit = self.commit_records(previous, files)
                    refs = [f"{sha}:refs/tags/experiment-source/{sha}" for sha in sorted(sources)]
                    refs.append(f"{commit}:refs/heads/{settings['records_branch']}")
                    result = self.git("push", "--atomic", settings["git_remote"], *refs, check=False)
                    if result.returncode == 0:
                        for run_id, run_files in changed.items():
                            atomic_write(self.state / "receipts" / f"{run_id}.json", json_text({
                                "digest": self.files_digest(run_files), "store_key": store_key,
                                "git_commit": commit, "synced_at": now()}))
                        print(f"Synced {len(changed)} run(s) to {settings['records_branch']} ({commit[:12]}).")
                        break
                    if attempt == 2:
                        raise WorkflowError("Git push failed; local records retained:\n" + result.stderr.decode(errors="replace")[-3000:])
                self.report()
            else:
                print("No pending record changes.")
            if failures:
                raise WorkflowError("Some archives remain pending:\n" + "\n".join(failures))

    def report(self):
        values = [read_json(p) for p in sorted((self.state / "runs").glob("*/manifest.json"))]
        report, csv_text = render_report(values, run_prefix="../runs")
        atomic_write(self.state / "reports" / "README.md", report)
        atomic_write(self.state / "reports" / "results.csv", csv_text)
        return self.state / "reports" / "README.md"

    def status(self):
        settings = self.settings()
        print(f"Storage: {settings['storage']}\nGit records: {settings['git_remote']}/{settings['records_branch']}")
        print(f"Local free space: {shutil.disk_usage(self.root).free / 2**30:.1f} GiB")
        key = digest(json_text(settings).encode())
        for path in sorted((self.state / "runs").glob("*/manifest.json")):
            m = read_json(path)
            receipt_path = self.state / "receipts" / f"{m['run_id']}.json"
            receipt = read_json(receipt_path) if receipt_path.exists() else {}
            synced = receipt.get("digest") == self.files_digest(self.local_files(m["run_id"])) and receipt.get("store_key") == key
            print(f"{m['run_id']}\t{m['status']}\t{m['artifact_state']}\t{'records-synced' if synced else 'records-pending'}")

    def restore(self, run_id, destination=None):
        safe_id(run_id)
        settings = self.storage_ready()
        destination = Path(destination).expanduser().resolve() if destination else self.state / "restored" / run_id
        if destination.exists():
            raise WorkflowError(f"Restore destination already exists (nothing overwritten): {destination}")
        commit = self.fetch_records(settings)
        if not commit:
            raise WorkflowError("No records branch exists yet. Run sync first.")
        data = {}
        for name in ("manifest.json", "artifacts.dvc", "notes.md"):
            result = self.git("show", f"{commit}:runs/{run_id}/{name}", check=False)
            if result.returncode:
                raise WorkflowError(f"Run {run_id} has no archived {name}.")
            data[name] = result.stdout
        manifest = json.loads(data["manifest.json"])
        if digest(data["artifacts.dvc"]) != manifest.get("artifact_pointer_sha256"):
            raise WorkflowError("Archived pointer checksum does not match the manifest.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Temporary, empty cache exercises a real read from the storage remote.
        with tempfile.TemporaryDirectory(prefix="restore-", dir=destination.parent) as temporary:
            temp = Path(temporary)
            self.dvc("init", "--no-scm", "-q", cwd=temp)
            self.dvc("remote", "add", "--local", "-d", "archive", settings["storage"], cwd=temp)
            for name, contents in data.items():
                (temp / name).write_bytes(contents)
            self.dvc("pull", "artifacts.dvc", "-r", "archive", "-q", cwd=temp)
            # Re-hash freshly restored content and compare the full DVC pointer.
            original = (temp / "artifacts.dvc").read_bytes()
            self.dvc("add", "--no-relink", "artifacts", "-q", cwd=temp)
            if (temp / "artifacts.dvc").read_bytes() != original:
                raise WorkflowError("Restored artifact checksum verification failed.")
            destination.mkdir()
            shutil.move(str(temp / "artifacts"), destination / "artifacts")
            for name, contents in data.items():
                (destination / name).write_bytes(contents)
        print(f"Restored and verified: {destination}\nSource commit: {manifest['source']['commit']}")

    def timer(self, action):
        unit_name = "research-sync-" + digest(str(self.root).encode())[:10]
        units = Path.home() / ".config" / "systemd" / "user"
        generated = self.state / "systemd"
        if action == "install":
            self.settings()
            units.mkdir(parents=True, exist_ok=True)

            def quote(value):
                return '"' + str(value).replace("%", "%%").replace("\\", "\\\\").replace('"', '\\"') + '"'

            invocation = " ".join(quote(v) for v in (sys.executable, Path(__file__).resolve(), "--root", self.root, "sync"))
            atomic_write(generated / f"{unit_name}.service", "[Unit]\nDescription=Archive research experiment records\n"
                         f"\n[Service]\nType=oneshot\nExecStart={invocation}\nTimeoutStartSec=1h\n")
            atomic_write(generated / f"{unit_name}.timer", "[Unit]\nDescription=Retry research archive every five minutes\n"
                         "\n[Timer]\nOnCalendar=*:0/5\nPersistent=true\nRandomizedDelaySec=20\n"
                         "\n[Install]\nWantedBy=timers.target\n")
            call(["systemctl", "--user", "link", str(generated / f"{unit_name}.service"), str(generated / f"{unit_name}.timer")])
            call(["systemctl", "--user", "daemon-reload"])
            call(["systemctl", "--user", "enable", "--now", f"{unit_name}.timer"])
        elif action == "remove":
            call(["systemctl", "--user", "disable", "--now", f"{unit_name}.timer"], check=False)
            for extension in ("timer", "service"):
                (units / f"{unit_name}.{extension}").unlink(missing_ok=True)
                (generated / f"{unit_name}.{extension}").unlink(missing_ok=True)
            call(["systemctl", "--user", "daemon-reload"])
        else:
            result = call(["systemctl", "--user", "status", f"{unit_name}.timer", "--no-pager"], check=False)
            print(result.stdout.decode(errors="replace"))
        print(f"Timer: {unit_name}.timer\nLogs: journalctl --user -u {unit_name}.service")


def md(value):
    return html.escape(str(value)).replace("|", "&#124;").replace("\n", " ")


def render_report(values, run_prefix="runs"):
    rows = sorted(values, key=lambda m: m["run_id"], reverse=True)
    metrics = sorted({key for m in rows for key in m.get("metrics", {})})
    headers = ["run_id", "name", "status", "artifact_state", "data_version", "metric_version", "seed", "source_commit", *metrics]
    csv_buffer = io.StringIO()
    writer = csv.writer(csv_buffer)
    writer.writerow(headers)
    report = ["# Experiment records", "", "실험별 목적·설정·명령·평가 조건은 manifest.json, 해석은 notes.md에 있습니다.",
              "체크포인트·로그·추론 결과는 artifacts.dvc가 가리키는 DVC 저장소에 보관됩니다.", "",
              "서로 다른 data_version / metric_version의 점수는 직접 비교하지 마세요. 실패·중단 실험도 표시합니다.", "",
              "| Run | Status | Artifacts | Data | Metric version | Seed | Metrics |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for m in rows:
        values = [m["run_id"], m["name"], m["status"], m["artifact_state"], m["data_version"], m["metric_version"],
                  m.get("seed", ""), m["source"]["commit"], *[m.get("metrics", {}).get(key, "") for key in metrics]]
        # Avoid spreadsheet formula execution when a user opens the exported CSV.
        writer.writerow(["'" + v if isinstance(v, str) and v.startswith(("=", "+", "-", "@")) else v for v in values])
        scores = ", ".join(f"{md(k)}={v:.6g}" for k, v in sorted(m.get("metrics", {}).items()))
        report.append(f"| [{md(m['run_id'])}]({run_prefix}/{m['run_id']}/manifest.json) · [notes]({run_prefix}/{m['run_id']}/notes.md) "
                      f"| {md(m['status'])} | {md(m['artifact_state'])} | {md(m['data_version'])} | {md(m['metric_version'])} | {md(m.get('seed', ''))} | {scores} |")
    report += ["", "## 복원", "", "원래 코드 작업 폴더에서 다음을 실행합니다:", "", "```bash",
               "bash auto_infra/scripts/exp restore RUN_ID", "```", "",
               "다른 장비에서는 같은 프로젝트 코드와 DVC를 설치하고, 실제 파일이 있는 저장소 경로/SSH 주소를 설정하세요.",
               "로컬 저장소는 해당 디스크에만 존재합니다. GitHub에는 대용량 파일 자체가 업로드되지 않습니다.", "",
               "원본 코드 커밋은 `experiment-source/<commit>` 태그로 함께 보존합니다.", ""]
    return "\n".join(report), csv_buffer.getvalue()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(Path(__file__).resolve().parents[2]), help=argparse.SUPPRESS)
    sub = parser.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init", help="Configure DVC storage and the records branch")
    init.add_argument("--storage", required=True)
    init.add_argument("--git-remote", default="origin")
    init.add_argument("--branch", default="experiment-records")
    init.add_argument("--min-free-gb", type=float, default=5.0)
    run = sub.add_parser("run", help="Execute user-defined command stages and archive the run")
    run.add_argument("workflow")
    run.add_argument("--parent")
    run.add_argument("--no-sync", action="store_true", help="Keep a local pending archive")
    validate = sub.add_parser("validate", help="Check a workflow and its committed source")
    validate.add_argument("workflow")
    sub.add_parser("sync", help="Recover interrupted runs and retry pending DVC/Git uploads")
    sub.add_parser("status", help="Show run and archive states")
    sub.add_parser("report", help="Generate a local Markdown and CSV report")
    restore = sub.add_parser("restore", help="Download and verify artifacts from the archive")
    restore.add_argument("run_id")
    restore.add_argument("--dest")
    note = sub.add_parser("note", help="Append research interpretation to a run (then sync)")
    note.add_argument("run_id")
    note.add_argument("--text", required=True)
    timer = sub.add_parser("timer", help="Manage the local five-minute sync timer")
    timer.add_argument("operation", choices=["install", "status", "remove"])
    args = parser.parse_args(argv)
    try:
        workspace = Workspace(args.root)
        if args.action == "init":
            workspace.initialize(args.storage, args.git_remote, args.branch, args.min_free_gb)
        elif args.action == "run":
            return workspace.execute(args.workflow, args.parent, args.no_sync)
        elif args.action == "validate":
            path, spec = workspace.spec(args.workflow)
            workspace.source(path, spec)
            workspace.storage_ready()
            print(f"Valid: {spec['name']} ({len(spec['steps'])} steps)")
        elif args.action == "sync":
            workspace.sync()
        elif args.action == "status":
            workspace.status()
        elif args.action == "report":
            print(workspace.report())
        elif args.action == "restore":
            workspace.restore(args.run_id, args.dest)
        elif args.action == "note":
            path = workspace.run_dir(args.run_id) / "notes.md"
            existing = path.read_text()
            atomic_write(path, existing + f"\n### {now()}\n\n{args.text}\n")
            workspace.sync()
        elif args.action == "timer":
            workspace.timer(args.operation)
        return 0
    except (WorkflowError, OSError, ValueError, KeyError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
