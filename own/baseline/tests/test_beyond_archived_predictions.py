import gzip
import hashlib
import json

import pytest

from scripts.archive_beyond_predictions import archive, open_predictions, verified_restore


@pytest.mark.parametrize("indexed", [False, True])
def test_restore_scored_predictions(tmp_path, indexed):
    raw = tmp_path / "predictions.jsonl"
    data = b'{"session":"a"}\n{"session":"b"}\n'
    raw.write_bytes(data)
    score = {"sessions": {"b": {}, "a": {}}, "predictions_sha256": hashlib.sha256(data).hexdigest()}
    if indexed:
        score["recordings"] = 2
    (tmp_path / "score.json").write_text(json.dumps(score))
    if indexed:
        archive(tmp_path)
    else:
        raw.with_suffix(".jsonl.gz").write_bytes(gzip.compress(data))
    raw.unlink()
    with open_predictions(tmp_path) as f:
        assert f.read() == data
    receipt = verified_restore(tmp_path, raw)
    assert receipt["raw_sha256"] == score["predictions_sha256"]
    assert raw.read_bytes() == data
    with pytest.raises(FileExistsError):
        verified_restore(tmp_path, raw)


def test_reject_different_archive_before_publication(tmp_path):
    original = b'{"session":"a", "count":3}\n'
    (tmp_path / "score.json").write_text(json.dumps({
        "sessions": {"a": {}}, "predictions_sha256": hashlib.sha256(original).hexdigest()
    }))
    (tmp_path / "predictions.jsonl.gz").write_bytes(gzip.compress(original.replace(b":3", b":4")))
    destination = tmp_path / "restored"
    with pytest.raises(ValueError, match="scored original"):
        verified_restore(tmp_path, destination)
    assert not destination.exists()
