"""Join the author's fixed-four scores to the original test metadata without running a local model."""
import csv
import hashlib
import io
import json
from pathlib import Path
from statistics import mean, median
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REV = '9f9f2b5'
KEY = 'reference_scale_invariant_signal_noise_ratio_i'


def main():
    def git(*args):
        return subprocess.check_output(['git', '-C', str(ROOT/'.artifacts/src/spatex'), *args])
    table = 'results/per_scene/pact_fixed4/1_4ch_fixed.csv'
    raw = git('show', f'{REV}:{table}')
    listing = json.loads(git('show', f'{REV}:results/SOURCES.json'))
    source = next(row for row in listing if row['public_file'] == table)
    author = {row['sample_key']:row for row in csv.DictReader(io.StringIO(raw.decode()))}
    assert set(author) == {f'1_4ch_fixed/{sid:06d}' for sid in range(500)}
    archive = ROOT/'.artifacts/data/spatex-official-testsets-e644e84/archives/1_4ch_fixed.tar.gz'
    release = json.loads((HERE.parent/'completion-20261203/spatex/author-release.json').read_bytes())
    with archive.open('rb') as stream:
        digest = hashlib.file_digest(stream, 'sha256').hexdigest()
    assert digest == next(s['sha256'] for s in release['archive_lfs_verified'] if s['name']==archive.name)
    rows = {}
    with tarfile.open(archive, 'r:gz') as tar:
        for entry in tar:
            path = Path(entry.name)
            if not (entry.isfile() and path.parent.name == 'meta' and path.suffix == '.json'):
                continue
            key = f'1_4ch_fixed/{path.stem}'
            assert key not in rows
            meta = json.load(tar.extractfile(entry))
            assert meta['n_valid_mics'] == int(author[key]['n_valid_mics']) == 4
            assert -5 <= meta['sir_db'] <= 5
            rows[key] = dict(last_interferer_sir=float(meta['sir_db']), si_snri=float(author[key][KEY]))
    assert rows.keys() == author.keys()
    def stats(part):
        values = [rows[k]['si_snri'] for k in sorted(part)]
        return dict(scenes=len(values), improvement_positive=sum(x>0 for x in values),
                    mean_si_snri_db=mean(values), median_si_snri_db=median(values))
    quiet = {key for key,row in rows.items() if row['last_interferer_sir']<0}
    result = dict(archive_lfs_sha256=digest, dataset_revision=release['dataset_revision'],
                  code_revision=git('rev-parse', REV).decode().strip(), table=table,
                  public_csv_sha256=hashlib.sha256(raw).hexdigest(), author_source=source,
                  negative_last_interferer_sir=stats(quiet), nonnegative_last_interferer_sir=stats(rows.keys()-quiet),
                  all=stats(rows), metric='author first-microphone SI-SNR improvement',
                  level='target relative to the last simulated interferer before PCM export, across valid microphones')
    (HERE/'spatex-published-sir.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
