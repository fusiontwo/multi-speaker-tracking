import json
from pathlib import Path

import pytest

from scripts.audit_beyond_count import isolated


def test_interrupted_inference_reuses_only_verified_observations(tmp_path, monkeypatch):
    sessions = [dict(session=s,dataset="corpus",recordings=[dict(recording="mono")]) for s in ("a","b")]
    result = tmp_path/"predictions.jsonl"
    calls = []
    def infer(command,check):
        sid = command[command.index("--session")+1]
        calls.append(sid)
        if calls == ["a","b"]:
            raise InterruptedError()
        p = Path(command[command.index("--output")+1])
        p.write_text(json.dumps(dict(session=sid,dataset="corpus",recording="mono",checkpoint_sha256="weights"))+"\n")
    monkeypatch.setattr("scripts.audit_beyond_count.subprocess.run",infer)
    contract = dict(checkpoint="weights",inputs="manifest")
    with pytest.raises(InterruptedError):
        isolated([],sessions,result,contract)
    assert not result.exists()
    isolated([],sessions,result,contract)
    assert calls == ["a","b","b"]
    assert [json.loads(s)["session"] for s in result.read_text().splitlines()] == ["a","b"]
    with pytest.raises(ValueError,match="Different input"):
        isolated([],sessions,result,dict(contract,inputs="other"))
    (tmp_path/"recordings/a.jsonl").write_text("{}")
    with pytest.raises(ValueError,match="prediction bytes"):
        isolated([],sessions,result,contract)
