"""Reuse the B installation's verified SoX -R PCM to complete the missing s80 inference."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parents[1]
art = root / ".artifacts"
outputs = art / "outputs"
input_dir = outputs / "diarizen-v2-independent-aishell4-soxr"
destination = outputs / "diarizen-independent-aishell4-soxr"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def bind_prepared_command(folder, command):
    """Bind freshly verified inputs before the frozen AMI runner first enters resume mode."""
    command_path = folder / "command.json"
    with (folder.parent / ("." + folder.name + ".start.lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if command_path.exists():
            if json.loads(command_path.read_bytes()) != command:
                raise ValueError(f"Unexpected saved command in {folder}")
            return
        if (folder/"recordings.json").exists() or any(folder.glob("*.rttm")):
            raise ValueError(f"Unbound inference outputs in {folder}")
        pending = command_path.with_suffix(".pending")
        pending.write_text(json.dumps(command, indent=2) + "\n")
        pending.replace(command_path)


def prepare():
    original = input_dir / "preprocessing.jsonl"
    other = outputs/"diarizen-aishell4-soxr/preprocessing.jsonl"
    matched = {r["uri"]:r for r in map(json.loads,other.read_text().splitlines())}
    rows = list(map(json.loads,original.read_text().splitlines()))
    assert len(rows)==len(matched)==20 and {r["uri"] for r in rows}==matched.keys()
    destination.mkdir(exist_ok=True)
    for row in rows:
        uid = row["uri"]
        for key in ("source_sha256","mono_wav_sha256","lossless_sha256"):
            assert row[key] == matched[uid][key]
        assert "-R" in row["command"]
        source = input_dir / (uid+".flac")
        assert sha(source) == row["lossless_sha256"]
        target = destination/source.name
        if not target.exists():
            os.link(source,target)
        assert sha(target) == row["lossless_sha256"]
    target = destination/original.name
    if not target.exists():
        pending = target.with_suffix(".pending")
        pending.write_bytes(original.read_bytes())
        pending.replace(target)
    assert sha(target)==sha(original)
    python, script, model, mode, folder, *options = sys.argv[2:]
    assert Path(folder).resolve() == destination.resolve() and (model, mode) == ("diarizen", "aishell4")
    assert Path(script).resolve() == root / "recipes/ami.py"
    bind_prepared_command(destination, [str(Path(python).absolute()), script, model, mode, folder, *options])


def summarize():
    sys.path.insert(0,str(here))
    from diarizen_cross_summary import overall
    result = {}
    for model in ("diarizen","diarizen-v2"):
        rows = {}
        folders = [outputs/(model+"-aishell4-soxr"),outputs/(model+"-independent-aishell4-soxr")]
        recordings = [{r["uri"]:r for r in json.loads((f/"recordings.json").read_bytes())} for f in folders]
        assert len(recordings[0])==20 and recordings[0].keys()==recordings[1].keys()
        for uid in recordings[0]:
            a,b=(r[uid] for r in recordings)
            assert a["input_sha256"]==b["input_sha256"]
            hyps = [sha(f/(uid+".rttm")) for f in folders]
            assert hyps==[a["output_sha256"],b["output_sha256"]]
            rows[uid] = dict(input_sha256=a["input_sha256"],outputs_sha256=hyps,byte_equal=hyps[0]==hyps[1])
        result[model]=dict(der=[overall(f/"dscore.txt") for f in folders],
                           byte_identical=sum(r["byte_equal"] for r in rows.values()),meetings=rows)
    out=here/"diarizen-repeatable.json"
    temp=out.with_suffix(".pending")
    temp.write_text(json.dumps(result,indent=1)+"\n")
    temp.replace(out)


if __name__=="__main__":
    {"prepare":prepare,"summarize":summarize}[sys.argv[1]]()
