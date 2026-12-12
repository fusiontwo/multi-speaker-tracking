"""Persist the bounded counterfactual result only after the two scorers finish all 50 rows."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def install(path, content):
    path.parent.mkdir(exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
        temp.write(content)
        temp.flush()
        os.fsync(temp.fileno())
        try:
            os.link(temp.name, path)
        except FileExistsError:
            assert read(path) == json.loads(content), path


def main():
    stage = Path((HERE/'ram-panel.path').read_text().strip())
    assert stage.parent == Path('/dev/shm') and stage.stat().st_uid == os.getuid()
    view = stage/'view'
    adapter = read(HERE/'kv/g3-training.json')
    implementation = hashlib.sha256((HERE/'kv/sharing.py').read_bytes()).hexdigest()
    roster = read(HERE/'g3-roster.json')['heldout']
    scores = read(view/'g3-scores.json')
    verdict = read(view/'g3-verdict.json')
    assert len(scores) == 7 and sum(map(len,verdict['cases'].values())) == 8
    outputs = {}
    for task, scenes in roster.items():
        for scene, qa in scenes:
            for mode in scores:
                if mode == 'query' and task != 'T4':
                    continue
                name = f'g3-predictions/{mode}-{scene}-{qa}.json'
                data = (view/name).read_bytes()
                r = json.loads(data)
                assert (r['id'], r['qa'], r['task'], r['mode']) == (scene, qa, task, mode)
                assert r['adapter_sha256'] == adapter['sha256'] and r['kv_implementation_sha256'] == implementation
                assert len(r['generated_token_ids']) == r['new_tokens'] + int(r['reached_eot'])
                assert scores[mode]['verified_common_fields'] > 0
                outputs[name] = data
    assert len(outputs) == 50 and sum(map(len,outputs.values())) < 3 * 2**20
    assert set((view/'g3-predictions').glob('*.json')) == {view/name for name in outputs}
    with Path(adapter['checkpoint']).open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for name,data in outputs.items():
            install(HERE/name,data)
        if (HERE/'g3-verdict.json').is_file():
            assert verdict == read(HERE/'g3-verdict.json') and scores == read(HERE/'g3-scores.json')
        else:
            # The ordinary producer can have an incomplete per-mode score from a previous run.
            prior = read(HERE/'g3-scores.json') if (HERE/'g3-scores.json').exists() else {}
            assert all(scores.get(mode) == row for mode,row in prior.items())
            pending = HERE/'g3-scores.ram-pending'
            pending.write_bytes((view/'g3-scores.json').read_bytes())
            pending.replace(HERE/'g3-scores.json')
            install(HERE/'g3-verdict.json',(view/'g3-verdict.json').read_bytes())


if __name__ == '__main__':
    main()
