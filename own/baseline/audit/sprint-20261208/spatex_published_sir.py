"""Match the archived fixed-array test scores to the author's original mixture metadata."""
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
    keys = {f'1_4ch_fixed/{sid:06d}' for sid in range(500)}
    def load(blob):
        records = list(csv.DictReader(io.StringIO(blob.decode())))
        rows = {row['sample_key']: row for row in records}
        assert len(records) == len(keys) and rows.keys() == keys
        return rows
    author = load(raw)
    variable_table = 'results/per_scene/pact_full/1_4ch_fixed.csv'
    variable_blob = git('show', f'{REV}:{variable_table}')
    variable = load(variable_blob)
    evidence = json.loads((ROOT/'evidence/inputs/spatex-fixed4-benchmark-ab-20261203.json').read_bytes())
    assert evidence['all_scene_csv_bytes_equal']
    for run in evidence['runs'].values():
        local_blob = Path(run['scene_csv']).read_bytes()
        assert hashlib.sha256(local_blob).hexdigest() == run['scene_csv_sha256']
        assert run['checkpoint_sha256'] == evidence['runs']['A']['checkpoint_sha256']
        assert run['scene_csv_sha256'] == evidence['runs']['A']['scene_csv_sha256']
    local = load(local_blob)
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
            assert all(float(local[key][field]) == meta[field] for field in ('rt60','azim_deg','sir_db','n_valid_mics'))
            rows[key] = dict(last_interferer_sir=float(meta['sir_db']), si_snri=float(author[key][KEY]))
    assert rows.keys() == author.keys()
    def stats(part, scores):
        values = [float(scores[k][KEY]) for k in sorted(part)]
        return dict(scenes=len(values), improvement_positive=sum(x>0 for x in values),
                    mean_si_snri_db=mean(values), median_si_snri_db=median(values))
    quiet = {key for key,row in rows.items() if row['last_interferer_sir']<0}
    def groups(scores):
        return dict(negative_last_interferer_sir=stats(quiet,scores),
                    nonnegative_last_interferer_sir=stats(keys-quiet,scores), all=stats(keys,scores))
    result = dict(archive_lfs_sha256=digest, dataset_revision=release['dataset_revision'],
                  code_revision=git('rev-parse', REV).decode().strip(), table=table,
                  public_csv_sha256=hashlib.sha256(raw).hexdigest(), author_source=source,
                  **groups(author), metric='first-microphone SI-SNR improvement',
                  local_fixed4_750=dict(**groups(local), checkpoint=evidence['runs']['A']['checkpoint_sha256'],
                                         scores_sha256=evidence['runs']['A']['scene_csv_sha256']),
                  published_variable_85=dict(**groups(variable), table=variable_table,
                                             public_csv_sha256=hashlib.sha256(variable_blob).hexdigest()),
                  level='target relative to the last simulated interferer before PCM export, across valid microphones')
    (HERE/'spatex-published-sir.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))


if __name__ == '__main__':
    main()
