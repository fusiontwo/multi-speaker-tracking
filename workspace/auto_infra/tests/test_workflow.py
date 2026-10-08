"""Integration tests use real DVC, real Git remotes, and harmless dummy files."""
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest


CLI = Path(__file__).resolve().parents[1] / "tools" / "experiments.py"


def command(args, cwd=None, check=True):
    result = subprocess.run([str(a) for a in args], cwd=cwd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=90)
    if check and result.returncode:
        raise AssertionError(result.stdout.decode() + result.stderr.decode())
    return result


class WorkflowIntegration(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.base = Path(self.temp.name)
        self.repo = self.base / "repo"
        self.root = self.repo / "workspace"
        self.root.mkdir(parents=True)
        self.remote = self.base / "remote.git"
        command(["git", "init", "--bare", self.remote])
        self.git("init", "-b", "main")
        self.git("config", "user.name", "Workflow Test")
        self.git("config", "user.email", "test@example.invalid")
        self.git("remote", "add", "origin", self.remote)
        (self.root / "auto_infra").mkdir()
        (self.root / "auto_infra/.gitignore").write_text("/.workflow/\n")
        (self.repo / "unrelated.txt").write_text("original\n")
        (self.root / "fixture.py").write_text(
            "import json, os, pathlib, sys, time\n"
            "out = pathlib.Path(os.environ['EXP_ARTIFACT_DIR'])\n"
            "mode = sys.argv[1]\n"
            "print('fixture ' + mode, flush=True)\n"
            "if mode == 'fail': sys.exit(7)\n"
            "if mode == 'sleep': time.sleep(60)\n"
            "if mode == 'train': (out / 'checkpoint.bin').write_bytes(b'checkpoint-v1' * 100)\n"
            "if mode == 'eval': (out / 'metrics.json').write_text(json.dumps({'score': 0.75}))\n"
        )
        self.write_spec()
        self.git("add", ".")
        self.git("commit", "-m", "Initial source")
        self.git("push", "origin", "main")
        self.cli("init", "--storage", self.base / "store", "--min-free-gb", "0")

    def tearDown(self):
        self.temp.cleanup()

    def git(self, *args, check=True):
        return command(["git", "-C", self.repo, *args], check=check)

    def cli(self, *args, check=True):
        return command([sys.executable, CLI, "--root", self.root, *args], check=check)

    def write_spec(self, modes=("train", "eval"), expect=True):
        text = ('name = "fixture"\npurpose = "Test archival without ML code"\n'
                'data_version = "tiny-v1"\nmetric_version = "metric-v1"\nseed = 42\n'
                f'expect_metrics = {str(expect).lower()}\n')
        for index, mode in enumerate(modes):
            text += f'\n[[steps]]\nname = "step{index}"\ncommand = ' + json.dumps([sys.executable, "fixture.py", mode]) + "\n"
        (self.root / "workflow.toml").write_text(text)

    def recommit(self):
        self.git("add", "workspace")
        self.git("commit", "-m", "Change workflow")

    def one_manifest(self):
        paths = list((self.root / "auto_infra/.workflow/runs").glob("*/manifest.json"))
        self.assertEqual(len(paths), 1)
        return paths[0], json.loads(paths[0].read_text())

    def remote_ref(self, ref):
        return command(["git", "--git-dir", self.remote, "rev-parse", ref]).stdout.strip()

    def test_archive_restore_and_preserve_user_index(self):
        # Existing, staged changes outside the declared source must survive.
        (self.repo / "unrelated.txt").write_text("user staged change\n")
        self.git("add", "unrelated.txt")
        original_index = (self.repo / ".git/index").read_bytes()
        main_before = self.remote_ref("refs/heads/main")
        self.cli("run", "workflow.toml")
        path, manifest = self.one_manifest()
        self.assertEqual(manifest["status"], "succeeded")
        self.assertEqual(manifest["artifact_state"], "uploaded")
        self.assertEqual(manifest["metrics"], {"score": 0.75})
        self.assertEqual(self.remote_ref("refs/heads/main"), main_before)
        self.assertEqual((self.repo / ".git/index").read_bytes(), original_index)
        self.assertEqual(self.remote_ref("refs/tags/experiment-source/" + manifest["source"]["commit"]), main_before)
        previous = self.remote_ref("refs/heads/experiment-records")
        self.cli("sync")
        self.assertEqual(self.remote_ref("refs/heads/experiment-records"), previous)
        target = self.base / "fresh-restore"
        self.cli("restore", manifest["run_id"], "--dest", target)
        actual = (target / "artifacts/checkpoint.bin").read_bytes()
        self.assertEqual(actual, b"checkpoint-v1" * 100)
        self.assertEqual(json.loads((target / "artifacts/metrics.json").read_text()), {"score": 0.75})
        second = self.cli("restore", manifest["run_id"], "--dest", target, check=False)
        self.assertNotEqual(second.returncode, 0)
        self.assertEqual((target / "artifacts/checkpoint.bin").read_bytes(), actual)
        self.cli("note", manifest["run_id"], "--text", "Useful baseline result.")
        notes = command(["git", "--git-dir", self.remote, "show",
                         f"experiment-records:runs/{manifest['run_id']}/notes.md"]).stdout
        self.assertIn(b"Useful baseline result.", notes)

    def test_failed_stage_is_archived_and_later_steps_do_not_run(self):
        self.write_spec(("train", "fail", "eval"))
        self.recommit()
        result = self.cli("run", "workflow.toml", check=False)
        self.assertEqual(result.returncode, 7, result.stderr.decode())
        path, manifest = self.one_manifest()
        self.assertEqual(manifest["status"], "failed")
        self.assertEqual(len(manifest["steps"]), 2)
        self.assertEqual(manifest["artifact_state"], "uploaded")
        self.assertFalse((path.parent / "artifacts/metrics.json").exists())
        self.assertIn("fixture fail", (path.parent / "artifacts/logs/step1.log").read_text())

    def test_offline_git_can_be_retried(self):
        self.git("remote", "set-url", "origin", self.base / "offline.git")
        result = self.cli("run", "workflow.toml", check=False)
        self.assertEqual(result.returncode, 3, result.stderr.decode())
        path, manifest = self.one_manifest()
        self.assertEqual(manifest["status"], "succeeded")
        self.assertEqual(manifest["artifact_state"], "cached")
        self.git("remote", "set-url", "origin", self.remote)
        self.cli("sync")
        self.assertEqual(json.loads(path.read_text())["artifact_state"], "uploaded")

    def test_artifact_upload_failure_records_metadata_and_retries(self):
        self.cli("run", "workflow.toml", "--no-sync")
        path, manifest = self.one_manifest()
        state = self.root / "auto_infra/.workflow"
        command([sys.executable, "-m", "dvc", "remote", "modify", "--local", "archive", "url",
                 "/proc/research-workflow-unwritable"], cwd=state)
        result = self.cli("sync", check=False)
        self.assertNotEqual(result.returncode, 0)
        archived = command(["git", "--git-dir", self.remote, "show",
                            f"experiment-records:runs/{manifest['run_id']}/manifest.json"]).stdout
        self.assertEqual(json.loads(archived)["artifact_state"], "pending")
        command([sys.executable, "-m", "dvc", "remote", "modify", "--local", "archive", "url",
                 self.base / "store"], cwd=state)
        self.cli("sync")
        self.assertEqual(json.loads(path.read_text())["artifact_state"], "uploaded")

    def test_metric_omission_and_uncommitted_source_are_detected(self):
        self.write_spec(("train",))
        result = self.cli("run", "workflow.toml", check=False)
        self.assertEqual(result.returncode, 2)
        self.assertFalse((self.root / "auto_infra/.workflow/runs").exists())
        self.recommit()
        result = self.cli("run", "workflow.toml", check=False)
        self.assertEqual(result.returncode, 65, result.stderr.decode())
        _, manifest = self.one_manifest()
        self.assertEqual(manifest["status"], "failed")
        self.assertIn("Expected artifacts/metrics.json", manifest["validation_errors"][0])

    def test_modified_artifacts_are_not_silently_reversioned(self):
        self.cli("run", "workflow.toml", "--no-sync")
        path, manifest = self.one_manifest()
        (path.parent / "artifacts/checkpoint.bin").write_bytes(b"changed after finalization")
        result = self.cli("sync", check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Archived artifacts changed", result.stderr.decode())

    def test_missing_storage_is_not_recreated(self):
        (self.base / "store").rename(self.base / "unmounted-store")
        result = self.cli("run", "workflow.toml", check=False)
        self.assertEqual(result.returncode, 2)
        self.assertFalse((self.base / "store").exists())

    def test_two_clients_merge_records_without_losing_runs(self):
        other_repo = self.base / "other-repo"
        command(["git", "clone", "--branch", "main", self.remote, other_repo])
        command(["git", "-C", other_repo, "config", "user.name", "Second Researcher"])
        command(["git", "-C", other_repo, "config", "user.email", "second@example.invalid"])
        other_root = other_repo / "workspace"
        other_cli = [sys.executable, CLI, "--root", other_root]
        command([*other_cli, "init", "--storage", self.base / "store", "--min-free-gb", "0"])
        self.cli("run", "workflow.toml", "--no-sync")
        command([*other_cli, "run", "workflow.toml", "--no-sync"])
        first = subprocess.Popen([sys.executable, str(CLI), "--root", str(self.root), "sync"],
                                 stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        second = subprocess.Popen([str(a) for a in [*other_cli, "sync"]],
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for process in (first, second):
            out, err = process.communicate(timeout=90)
            self.assertEqual(process.returncode, 0, out.decode() + err.decode())
        listing = command(["git", "--git-dir", self.remote, "ls-tree", "-r", "--name-only", "experiment-records"]).stdout.decode()
        self.assertEqual(listing.count("/manifest.json"), 2)

    def test_incomplete_finalization_can_be_recovered(self):
        self.cli("run", "workflow.toml", "--no-sync")
        path, manifest = self.one_manifest()
        manifest.pop("artifact_pointer_sha256")
        manifest["artifact_state"] = "writing"
        path.write_text(json.dumps(manifest))
        self.cli("sync")
        self.assertEqual(json.loads(path.read_text())["artifact_state"], "uploaded")

    def test_killed_runner_is_recovered_and_archived(self):
        self.write_spec(("train", "sleep"), expect=False)
        self.recommit()
        process = subprocess.Popen([sys.executable, str(CLI), "--root", str(self.root), "run",
                                    "workflow.toml", "--no-sync"], stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        child_pid = None
        try:
            deadline = time.monotonic() + 20
            while time.monotonic() < deadline:
                paths = list((self.root / "auto_infra/.workflow/runs").glob("*/manifest.json"))
                if paths:
                    manifest = json.loads(paths[0].read_text())
                    if len(manifest["steps"]) == 2 and manifest.get("child_pid"):
                        child_pid = manifest["child_pid"]
                        break
                time.sleep(0.1)
            self.assertIsNotNone(child_pid)
            process.kill()
            process.wait(timeout=10)
            try:
                os.killpg(child_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            time.sleep(0.2)
            self.cli("sync")
            _, manifest = self.one_manifest()
            self.assertEqual(manifest["status"], "interrupted")
            self.assertEqual(manifest["artifact_state"], "uploaded")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            if child_pid:
                try:
                    os.killpg(child_pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            process.stderr.close()


if __name__ == "__main__":
    unittest.main()
