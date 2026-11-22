import pytest
from baselines.beyond_der.train_cached import retained_checkpoints


def test_retention_matches_all_epoch_top_ten():
    entries = [dict(path=f'epoch_{i:03d}.pt', der=(i*7 % 13)/13, split='dev', count_mode='estimated') for i in range(30)]
    kept = []
    for entry in entries:
        kept, _ = retained_checkpoints(kept+[entry])
    assert kept == sorted(entries, key=lambda x: (x['der'], x['path']))[:10]
    with pytest.raises(ValueError, match='dev'):
        retained_checkpoints([dict(entries[0], split='test')])
    with pytest.raises(ValueError, match='distinct'):
        retained_checkpoints([entries[0], entries[0]])
