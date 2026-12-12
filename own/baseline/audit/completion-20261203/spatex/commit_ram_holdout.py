"""Commit only verified small per-scene receipts from the RAM-only evaluation."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def install(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        try:
            os.link(stream.name, path)
        except FileExistsError:
            assert path.read_bytes() == data, path


def main():
    view = Path((HERE/'ram-holdout.path').read_text().strip()) / 'view'
    assert view.parent.parent == Path('/dev/shm') and view.is_dir()
    transfer = read(view/'cpu-transfer.json')
    assert transfer['prior_paired_available'] and transfer['positive_control']
    comparison = read(view/'cpu-comparison.json')
    scores = read(view/'scores.json')
    assert set(comparison) == {'corrected','standard','paired','release85'}
    assert scores['corrected'] == read(HERE/'scores.json')['corrected']
    assert scores['standard'] == read(HERE/'scores.json')['standard']
    model = read(HERE/'paired/training-verified.json')
    assert model['compared_updates'] == 12 and model['consumed_presentations'] == 24
    roster = read(HERE.parents[1]/'spatex-full-pair-training/direction/corrected/preflight.json')['groups']['heldout']['rows']
    hashes = []
    proof = []
    total = 0
    for meta in roster:
        name = f"dev-{meta['i']}.json"
        data = (view/'paired'/name).read_bytes()
        receipt = json.loads(data)
        assert receipt['fingerprint'].endswith(model['endpoint_sha256']) and receipt['row']['mix'] == meta['mix']
        assert receipt['row']['dataset_index'] == meta['i']
        hashes.append(hashlib.sha256(data).hexdigest())
        proof.append((HERE/'paired'/name, data))
        total += len(data)
    assert len(hashes) == 16 and hashes == comparison['paired']['sha256'] and total < 65536
    for path, data in proof:
        install(path, data)
    # Keep the producer's historical score file until it completes its own resume.
    report = dict(endpoint_sha256=model['endpoint_sha256'], sources=hashes, per_scene_bytes=total,
                  scores=scores['paired'], transfer=transfer, at=time.time())
    target = HERE/'paired-ram-verified.json'
    if target.exists():
        previous = read(target)
        assert all(previous[k] == v for k,v in report.items() if k != 'at')
    else:
        install(target, (json.dumps(report, indent=2)+'\n').encode())


if __name__ == '__main__':
    main()
