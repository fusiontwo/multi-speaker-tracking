"""Exercise the release launcher's restart check on real completed and missing recordings."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

BASE = Path(__file__).resolve().parents[1]
ROOT = (BASE / ".artifacts").resolve()
ENTRY = BASE / "recipes/moss_release_eval.py"
CASES = (
    ("aishell", "moss-aishell-original", "moss", 20, ["--aishell-original"]),
    ("aishell", "moss-aishell-original-independent", "moss-independent", 20, ["--aishell-original"]),
    ("alimeeting", "moss-ali-mean", "moss", 20, []),
    ("alimeeting", "moss-alimeeting-independent", "moss-independent", 20, []),
    ("google", "moss-google-independent", "moss-independent", 25, []),
)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(py, dataset, folder, options):
    return subprocess.run([py, ENTRY, dataset, folder, "--list-pending", *options], capture_output=True, text=True)


def main():
    boot = int(next(line.split()[1] for line in Path("/proc/stat").read_text().splitlines() if line.startswith("btime ")))
    results = {}
    for dataset, name, env, total, options in CASES:
        folder = ROOT / "outputs" / name
        py = ROOT / "env" / env / "bin/python"
        meta = (ROOT / "data/alimeeting/moss-far-mean.jsonl" if dataset == "alimeeting" else
                ROOT / "data" / ("moss-" + dataset) / "validation/metadata.jsonl")
        names = [Path(json.loads(line)["file_name"]).stem + ".json" for line in meta.read_text().splitlines()]
        assert len(names) == len(set(names)) == total
        before = {i:sha(folder / f) for i, f in enumerate(names) if (folder / f).is_file()}
        started = time.monotonic()
        command = check(py, dataset, folder, options)
        command.check_returncode()
        elapsed = time.monotonic() - started
        pending = list(map(int, command.stdout.split()))
        assert set(pending).isdisjoint(before)
        verified = {i:sha(folder / f) for i, f in enumerate(names) if i not in pending}
        assert all(verified[i] == v for i,v in before.items())
        results[name] = dict(command=list(map(str,command.args)), seconds=elapsed, total=total, pending=pending,
                             verified_outputs=verified,
                             outputs_published_before_boot=sum((folder / names[i]).stat().st_mtime < boot for i in verified))
    py = ROOT / "env/moss/bin/python"
    first = ROOT / "outputs/moss-aishell-original/val_000000.json"
    with TemporaryDirectory() as location:
        folder = Path(location)
        options = ["--aishell-original", "--start", "0", "--count", "1"]
        part = folder / "val_000000.json.pending"
        part.write_text(first.read_text())
        absent = check(py,"aishell",folder,options)
        assert absent.returncode == 0 and absent.stdout.split() == ["0"]
        dest = folder / "val_000000.json"
        part.rename(dest)
        ok = check(py,"aishell",folder,options)
        assert ok.returncode == 0 and not ok.stdout.strip()
        wrong = check(ROOT / "env/moss-independent/bin/python","aishell",folder,options)
        assert wrong.returncode and "AssertionError" in wrong.stderr
        record = json.loads(dest.read_text())
        record["input_sha256"] = "0" * 64
        dest.write_text(json.dumps(record))
        damaged = check(py,"aishell",folder,options)
        assert damaged.returncode and "AssertionError" in damaged.stderr
        record = json.loads(first.read_text())
        record["raw_text"] += "changed"
        dest.write_text(json.dumps(record,ensure_ascii=False))
        dest.with_suffix(".prediction.sha256").write_text(sha(first)+"\n")
        changed_text = check(py,"aishell",folder,options)
        assert changed_text.returncode and "Prediction checksum mismatch" in changed_text.stderr
    proof = dict(time_utc=datetime.now(timezone.utc).isoformat(), boot_epoch=boot,
                 release_entry_sha256=sha(ENTRY), live_folders=results,
                 controls=dict(unpublished_pending_kept=True, correct_complete_skipped=True,
                               wrong_environment_rejected=True, altered_input_hash_rejected=True,
                               altered_transcript_rejected_against_receipt=True),
                 scope="Read-only validation at restart. Counts refer to completed recordings, not full benchmark scores.")
    dest = BASE / "evidence/inputs/moss-reboot-gpu-queue.json"
    dest.write_text(json.dumps(proof, indent=2) + "\n")
    print([(n,len(v["verified_outputs"]),v["outputs_published_before_boot"]) for n,v in results.items()])


if __name__ == "__main__":
    main()
