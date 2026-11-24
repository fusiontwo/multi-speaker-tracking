import numpy as np
import pytest
from experiments.replay_geometric_scoring import paired_scores


def test_dry_reference_registration_applies_one_clock_to_both_actions():
    rng = np.random.default_rng(2026)
    reference = rng.normal(size=64000)
    delay = 450
    observed = np.r_[np.zeros(delay), reference, np.zeros(100)]
    scores = paired_scores(reference, {'mic':observed,'same':observed.copy()}, delay)
    assert scores['mic'] == scores['same']
    assert scores['mic']['0'] == pytest.approx(1,abs=1e-5)
    assert scores['mic']['80'] < scores['mic']['0']


def test_empirical_and_geometric_separator_identities_are_independent(tmp_path, monkeypatch):
    import json
    from experiments import replay_geometric_scoring as scorer

    locations = {}
    for name in ("ROOT", "EMPIRICAL"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "protocol.json").write_text(json.dumps({"checkpoint_sha256": name}))
        monkeypatch.setattr(scorer, name, folder)
        locations[name] = folder
    empirical = locations["EMPIRICAL"]
    (empirical / "inference_protocol.json").write_text(json.dumps({"cohort": scorer.digest(empirical / "protocol.json")}))
    assert scorer.separator_weights() == {"geometry":"ROOT", "empirical":"EMPIRICAL", "raw_single":None}
    (empirical / "protocol.json").write_text(json.dumps({"checkpoint_sha256":"ROOT"}))
    with pytest.raises(ValueError, match="Empirical extraction"):
        scorer.separator_weights()
