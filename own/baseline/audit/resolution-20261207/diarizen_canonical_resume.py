"""Revalidate a complete AISHELL run using the interpreter path required by the frozen verifier."""
import ctypes
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

here = Path(__file__).resolve().parent
root = here.parents[1]
art = (root / ".artifacts").resolve()
primary = art / "outputs/diarizen-independent-aishell4-soxr"
archive = primary.with_name(primary.name + "-observed-command-20261207")
candidate = primary.with_name(primary.name + "-canonical-resume-20261207")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def link_verified(src, dst):
    if not dst.exists():
        os.link(src, dst)
    if not dst.samefile(src):
        raise ValueError(f"Candidate already contains another file at {dst}")


def score_comparison(old, new):
    before, after = (path.read_text().splitlines() for path in (old, new))
    assert len(before) == len(after) == 23 and before[:2] == after[:2]
    metrics = re.split(r"\s{2,}", before[0].strip())[1:]
    differences = []
    for l, r in zip(before[2:], after[2:], strict=True):
        left = l.replace("*** OVERALL ***", "OVERALL").split()
        right = r.replace("*** OVERALL ***", "OVERALL").split()
        assert len(left) == len(right) == len(metrics) + 1
        assert left[:2] == right[:2] and metrics[0] == "DER"
        for label, a, b in zip(metrics[1:], left[2:], right[2:], strict=True):
            if a != b:
                differences.append(dict(recording=left[0], metric=label, initial=a, current=b))
    return differences


def main():
    receipt = here/"diarizen-canonical-resume.json"
    if primary.is_symlink() and receipt.exists():
        assert primary.samefile(candidate) and sha(primary/"command.json") == json.loads(receipt.read_bytes())["current_command_sha256"]
        return
    original = archive if primary.is_symlink() else primary
    assert original.is_dir() and not original.is_symlink()
    observed = json.loads((original/"command.json").read_bytes())
    expected = art/"env/diarizen-independent/bin/python"
    alias = Path(observed[0])
    assert alias != expected and alias.parent.parent.samefile(expected.parent.parent) and alias.samefile(expected)
    assert observed[1:4] == ["recipes/ami.py", "diarizen", "aishell4"] and "--sox-repeatable" in observed
    candidate.mkdir(exist_ok=True)
    command = [str(expected), *observed[1:4], str(candidate), *observed[5:]]
    cmd_file = candidate/"command.json"
    if not cmd_file.exists():
        with cmd_file.open("x") as f:
            json.dump(command, f, indent=2)
            f.write("\n")
    published_command = [str(expected), *observed[1:4], str(primary), *observed[5:-1],
                         str((root/observed[-1]).resolve())]
    assert observed[-2] == "--share-identical-mono"
    assert json.loads(cmd_file.read_bytes()) in (command, published_command)
    roster = json.loads((original/"recordings.json").read_bytes())
    assert len(roster) == len({row["uri"] for row in roster}) == 20
    for row in roster:
        for ext, key in ((".flac", "input_sha256"), (".rttm", "output_sha256")):
            path = original / (row["uri"] + ext)
            assert sha(path) == row[key]
            link_verified(path, candidate/path.name)
    for name in ("recordings.json", "preprocessing.jsonl"):
        link_verified(original/name, candidate/name)
    # Include no score in the initial candidate. Native --resume checks all PCM
    # and hypothesis hashes and runs original dscore using those saved predictions.
    if json.loads(cmd_file.read_bytes()) == command:
        subprocess.run([command[0], "-B", *command[1:], "--resume"], cwd=root, check=True)
    differences = score_comparison(original/"dscore.txt", candidate/"dscore.txt")
    assert sha(candidate/"recordings.json") == sha(original/"recordings.json")
    assert sha(candidate/"preprocessing.jsonl") == sha(original/"preprocessing.jsonl")
    if not primary.is_symlink():
        # Publish only a completed, independently checked directory. Exchange the
        # symlink and directory atomically; the initial bundle survives at archive.
        with (primary.parent/("."+primary.name+".start.lock")).open("a") as lease, (original/".run.lock").open("a") as run:
            fcntl.flock(lease, fcntl.LOCK_EX)
            fcntl.flock(run, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if json.loads(cmd_file.read_bytes()) == command:
                link_verified(cmd_file, candidate/"command.stage-verification.json")
                pending = cmd_file.with_suffix(".pending")
                pending.write_text(json.dumps(published_command, indent=2)+"\n")
                pending.replace(cmd_file)
            if not archive.is_symlink():
                archive.symlink_to(candidate.name, target_is_directory=True)
            assert os.readlink(archive) == candidate.name
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.renameat2(-100, os.fsencode(primary), -100, os.fsencode(archive), 2) != 0:
                raise OSError(ctypes.get_errno(), "renameat2(RENAME_EXCHANGE)")
    assert primary.samefile(candidate) and not archive.is_symlink() and archive.is_dir()
    subprocess.run([published_command[0], "-B", *published_command[1:], "--resume"], cwd=root, check=True)
    info = dict(initial_bundle=str(archive), initial_command=observed, current_bundle=str(candidate),
                stage_command=[*command,"--resume"], current_command=[*published_command,"--resume"], initial_command_sha256=sha(archive/"command.json"),
                current_command_sha256=sha(candidate/"command.json"), venv=str(expected.parent.parent),
                shared_venv_config_sha256=sha(expected.parent.parent/"pyvenv.cfg"),
                recordings=len(roster), hypotheses_reused=len(roster), fresh_inference=0,
                initial_dscore_sha256=sha(archive/"dscore.txt"), canonical_dscore_sha256=sha(candidate/"dscore.txt"),
                exact_der_rows=21, changed_auxiliary_scores=differences, input_manifest_sha256=sha(candidate/"preprocessing.jsonl"))
    path = here/"diarizen-canonical-resume.json"
    tmp = path.with_suffix(".pending")
    tmp.write_text(json.dumps(info, indent=2)+"\n")
    tmp.replace(path)


if __name__ == "__main__":
    main()
