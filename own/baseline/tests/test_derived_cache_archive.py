import json
import pytest
from evaluation.derived_cache_archive import archive_file, restore_file


def test_exact_restore_and_idempotent_archive(tmp_path):
    p = tmp_path/'features.ark'
    original = bytes(range(256))*900
    p.write_bytes(original)
    row = archive_file(p, tmp_path)
    assert not p.exists() and row['byte_exact_roundtrip']
    assert archive_file(p, tmp_path) == row
    restore_file(p.with_suffix('.ark.archive.json'), tmp_path)
    assert p.read_bytes() == original
    assert archive_file(p, tmp_path) == row


def test_corrupt_archive_and_changed_original_rejected(tmp_path):
    p = tmp_path/'features.ark'; p.write_bytes(b'original'*1000)
    archive_file(p, tmp_path)
    receipt = p.with_suffix('.ark.archive.json')
    p.write_bytes(b'new user work')
    with pytest.raises(ValueError, match='replace changed'):
        restore_file(receipt, tmp_path)
    assert p.read_bytes() == b'new user work'
    p.with_suffix('.ark.gz').write_bytes(b'corrupt')
    with pytest.raises(ValueError, match='corruption'):
        restore_file(receipt, tmp_path)


def test_raw_data_and_symlinks_rejected(tmp_path):
    other = tmp_path/'raw'; other.mkdir()
    p = other/'input.ark'; p.write_bytes(b'data')
    derived = tmp_path/'derived'; derived.mkdir()
    with pytest.raises(ValueError): archive_file(p, derived)
    alias = derived/'alias.ark'; alias.symlink_to(p)
    with pytest.raises(ValueError): archive_file(alias, derived)
    assert p.read_bytes() == b'data'
