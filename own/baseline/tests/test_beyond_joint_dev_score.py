import json
import pytest

from scripts.score_beyond_joint_dev import score


def test_uncached_development_score_keeps_training_only_domain_unscored(tmp_path):
    def save(name, value):
        (tmp_path/name).write_text(json.dumps(value))

    save("validation_001.json", [dict(dataset="ami", session="dev", reference_speaker_seconds=10,
        miss_seconds=1, false_alarm_seconds=2, confusion_seconds=1, estimated_count=3, reference_count=4)])
    save("provenance.json", dict(batch_statistics="per_recording", datasets=["ami","aishell4"],
        initialization_sha256="sha", train_groups=["aishell4:train"], dev_groups=["ami:dev"]))
    save("validation_index.json", [dict(path="epoch_001.pt", count_mode="estimated", der=.4)])
    save("training.jsonl", dict(epoch=1, steps=1, validation_der=.4))
    (tmp_path/"epoch_001.pt").write_bytes(b"fixture")
    result = score(tmp_path)
    assert result["all_domains"]["DER_percent"] == 40
    assert result["by_corpus"]["aishell4"]["recordings"] == 0
    assert result["by_corpus"]["aishell4"]["DER_percent"] is None
    assert "feature_evidence.json" not in result["files_sha256"]
    row = json.loads((tmp_path/"provenance.json").read_text())
    del row["batch_statistics"]
    save("provenance.json", row)
    with pytest.raises(FileNotFoundError):
        score(tmp_path)
