"""Archive only two reproducible intermediate ARKs in 60 completed NSD runs."""
import argparse
import json
from pathlib import Path
from evaluation.derived_cache_archive import archive_file, restore_file, atomic_json


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--restore', action='store_true')
    a = p.parse_args()
    root = Path('results/metrics/nsd_full_cohort')
    rows = []
    for split, count in [('dev', 6), ('test', 54)]:
        done = json.loads((root / split / 'completion.json').read_text())
        if done['recordings'] != count:
            raise ValueError('Incomplete cohort')
        for index in range(count):
            run = root / split / f'{index:03d}'
            if json.loads((run/'run.json').read_text())['status'] != 'completed_qualified_component':
                raise ValueError('Only completed derived caches may be archived')
            for name in ['gmm_spliced.ark', 'ivector_spliced.ark']:
                path = run/'frontend'/name
                if a.restore:
                    restore_file(path.with_suffix('.ark.archive.json'), root)
                else:
                    rows.append(archive_file(path, root, '/dev/shm/multispeaker_archive_staging'))
            print(json.dumps(dict(split=split, recording=index, mode='restore' if a.restore else 'archive')), flush=True)
    if not a.restore:
        result = dict(scope='Two derived frontend caches per completed NSD recording; original audio and all final predictions unchanged',
            files=rows, original_bytes=sum(r['original_bytes'] for r in rows),
            archive_bytes=sum(r['archive_bytes'] for r in rows),
            restore_command='.venv/bin/python -m scripts.archive_nsd_frontends --restore')
        atomic_json(root/'frontend_archive.json', result)
        print(json.dumps({k:v for k,v in result.items() if k != 'files'}), flush=True)


if __name__ == '__main__':
    main()
