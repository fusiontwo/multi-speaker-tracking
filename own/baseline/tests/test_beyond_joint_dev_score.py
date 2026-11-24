import json
import pytest

from scripts.score_beyond_joint_dev import count_group, score


def test_count_group_weights_the_references_and_uses_the_inference_count():
    components = dict(reference_speaker_seconds=10,miss_seconds=0,false_alarm_seconds=0,confusion_seconds=0)
    rows = [dict(components,reference_count=2,estimated_count=4,predicted_count=2,JER=.25),
            dict(components,reference_count=6,estimated_count=4,predicted_count=2,JER=.75)]
    result = count_group(rows)
    assert result["JER_percent"] == 62.5
    assert result["exact"] == result["within_one"] == result["signed_count_bias"] == 0
    assert count_group([])["JER_percent"] is None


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
    (tmp_path/"validation_002.json").write_bytes((tmp_path/"validation_001.json").read_bytes())
    (tmp_path/"epoch_002.pt").write_bytes(b"second checkpoint")
    save("validation_index.json", [dict(path="epoch_002.pt", count_mode="estimated", der=.4)])
    with (tmp_path/"training.jsonl").open("a") as stream:
        stream.write("\n"+json.dumps(dict(epoch=2, steps=2, validation_der=.4))+"\n")
    second = score(tmp_path, epoch=2)
    assert second["updates"] == second["epoch"] == 2
    assert "epoch_002.pt" in second["files_sha256"]
    row = json.loads((tmp_path/"provenance.json").read_text())
    del row["batch_statistics"]
    save("provenance.json", row)
    with pytest.raises(FileNotFoundError):
        score(tmp_path, epoch=2)
