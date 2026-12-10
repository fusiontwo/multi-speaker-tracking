"""Combine original VoxConverse turns and run DiariZen dscore on verified raw outputs."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = (Path(__file__).resolve().parents[1] / '.artifacts').resolve()


def reference(corpus, rows, subset=None):
    pieces = []
    for row in rows:
        uid = row['uid']
        if subset is not None and uid != subset:
            continue
        data = (corpus / 'refs' / (uid + '.rttm')).read_bytes()
        assert hashlib.sha256(data).hexdigest() == row['reference_sha256']
        for raw in data.splitlines():
            if raw.strip():
                fields = raw.split()
                assert len(fields) >= 9 and fields[0] == b'SPEAKER' and fields[1].decode() == uid
                pieces.append(raw)
    assert pieces
    return b'\n'.join(pieces) + b'\n'


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('run', type=Path)
    p.add_argument('--pilot', type=Path)
    a = p.parse_args()
    corpus = ROOT / 'data/voxconverse'
    rows = json.loads((corpus/'manifest.json').read_text())
    recordings = {r['uri']:r for r in json.loads((a.run/'recordings.json').read_text())}
    assert len(rows) == len(recordings) == 232
    assert {r['uid'] for r in rows} == set(recordings)
    if a.pilot:
        # Shortest recording by frame count, selected before scoring.
        rows = [min(rows, key=lambda r:r['frames'])]
        out = a.pilot
        out.mkdir(exist_ok=False)
    else:
        out = a.run
    hypotheses = []
    for row in rows:
        uid = row['uid']
        hyp = a.run / (uid+'.rttm')
        assert hashlib.sha256(hyp.read_bytes()).hexdigest() == recordings[uid]['output_sha256']
        assert row['lossless_sha256'] == recordings[uid]['input_sha256']
        hypotheses.append(hyp)
    ref = out/'reference.txt'
    new = reference(corpus, rows)
    if ref.is_file():
        old = ref.read_bytes()
        assert old.split() == new.split()
        if old != new and not (out/'reference-before.txt').exists():
            (out/'reference-before.txt').write_bytes(old)
    ref.write_bytes(new)
    cmd = [sys.executable, str(ROOT/'src/diarizen/dscore/score.py'), '-r',str(ref),'-s',*map(str,hypotheses),'--collar','0','--n_digits','15']
    tmp = out/'dscore.partial'
    with tmp.open('w') as log:
        subprocess.run(cmd, check=True, stdout=log)
    assert '*** OVERALL ***' in tmp.read_text()
    tmp.replace(out/'dscore.txt')
    print((out/'dscore.txt').read_text().splitlines()[-1])


if __name__ == '__main__':
    main()
