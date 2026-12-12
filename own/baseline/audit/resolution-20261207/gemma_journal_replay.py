"""Fault injection on copies of the immutable T1-first optimizer checkpoint's commit journal."""
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch

here=Path(__file__).resolve().parent
source=here.parent/"final-20261206"
sys.path.insert(0,str(source))
from gemma_journal import read_commits, reconcile


def test():
    checkpoint=source/"gemma/checkpoints/t1-first-01071.pt"
    saved=torch.load(checkpoint,map_location="cpu",weights_only=False,mmap=True)
    history=saved["history"]
    step=saved["global_step"]
    assert step==1071 and len(history)==step and saved["next_sample"]==8*step
    assert all(int(m["step"])==step for m in saved["opt"]["state"].values())
    # Do not modify either the checkpoint or the live append-only journal.
    lines=(source/"gemma/commits.jsonl").read_bytes().splitlines(keepends=True)[:step]
    assert len(lines)==step
    cases={"intact":lines,"missing_one":lines[:-1],"partial_line":lines[:-1]+[lines[-1][:20]],
           "missing_three":lines[:-3],"extra_partial":lines+[b'{"step":10'],"empty_journal":[],"interior_gap":lines[:925]+lines[926:]}
    result={}
    with TemporaryDirectory() as folder:
        path=Path(folder)/"receipts.jsonl"
        for name,case in cases.items():
            path.write_bytes(b"".join(case))
            try:
                old_position=json.loads(path.read_text().splitlines()[-1])["step"]
            except (json.JSONDecodeError, IndexError):
                old_position="invalid JSON"
            reconcile(path,history)
            rows,raw,torn=read_commits(path)
            assert not torn and [v["step"] for v in rows]==list(range(1,step+1))
            for row,entry in zip(rows,history,strict=True):
                assert row["train"]==entry["seconds"] and abs(row["ce"]-sum(entry["loss"])/8)<1e-9
            assert all(line in raw.splitlines(keepends=True) for line in case if line.endswith(b"\n"))
            reconcile(path,history)
            assert path.read_bytes()==raw
            result[name]=dict(old_position=old_position,recovered_position=rows[-1]["step"],
                              missing_save_times=sum(r["save"] is None for r in rows),repeat_identical=True)
        for name,case in (("journal_ahead",lines+[b'{"step":1072}\n']),("duplicate_update",lines[:925]+lines[924:])):
            original=b"".join(case)
            path.write_bytes(original)
            try:
                reconcile(path,history)
            except ValueError as error:
                result[name]=str(error)
            else:
                raise AssertionError(name)
            assert path.read_bytes()==original
    with checkpoint.open("rb") as stream:
        digest=hashlib.file_digest(stream,"sha256").hexdigest()
    return dict(checkpoint_sha256=digest,adam=step,active_adam_slots=len(saved["opt"]["state"]),
                sampler_position=saved["next_sample"],cases=result)


if __name__=="__main__":
    out=here/"gemma-journal-replay.json"
    tmp=out.with_suffix(".pending")
    tmp.write_text(json.dumps(test(),indent=1)+"\n")
    tmp.replace(out)
