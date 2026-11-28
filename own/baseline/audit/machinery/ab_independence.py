"""Read-only check that the A and B run folders of every PASS unit are physically separate.

For each PASS unit of the snapshot: walk A and B (no symlink following), collect regular-file inodes,
report shared inodes (hard links between A and B), symlinks in B that resolve into A (and vice versa),
symlinks that leave the run folder, file counts, mtime ranges, and the interpreter recorded in
command.json / protocol.json / configuration.json if present.
"""
import csv
import json
import os
import sys
from pathlib import Path

base = Path('/home/yereum/proj/multi-speaker/own/baseline')
snap = Path(sys.argv[1])
out = Path(sys.argv[2])
rows = list(csv.DictReader(snap.open(newline='')))


def walk(folder):
    inodes, links, n, mt = {}, [], 0, []
    for dirpath, dirnames, filenames in os.walk(folder, followlinks=False):
        for name in filenames + [d for d in dirnames if os.path.islink(os.path.join(dirpath, d))]:
            p = os.path.join(dirpath, name)
            st = os.lstat(p)
            if os.path.islink(p):
                links.append((os.path.relpath(p, folder), os.path.realpath(p)))
            elif os.path.isfile(p):
                inodes[(st.st_dev, st.st_ino)] = os.path.relpath(p, folder)
                n += 1
                mt.append(st.st_mtime)
                if st.st_nlink > 1:
                    pass
    return inodes, links, n, (min(mt) if mt else None, max(mt) if mt else None)


def interp(folder):
    found = {}
    for name in ('command.json', 'protocol.json', 'configuration.json', 'runtime.json'):
        p = folder / name
        if p.is_file():
            try:
                d = json.loads(p.read_bytes())
            except Exception as e:  # noqa
                found[name] = f'unreadable: {e}'
                continue
            if isinstance(d, list):
                found[name] = d[0] if d else None
            elif isinstance(d, dict):
                for k in ('python', 'executable', 'command', 'argv', 'environment'):
                    if k in d:
                        v = d[k]
                        found[name + ':' + k] = v[0] if isinstance(v, list) and v else v
    return found


report = []
seen = set()
for r in rows:
    if r['status'] != 'PASS' or r['condition_id'] in seen:
        continue
    seen.add(r['condition_id'])
    runs = [e for e in json.loads(r['evidence_path']) if e.startswith('.artifacts/outputs')]
    assert len(runs) == 2, runs
    a, b = (base / x for x in runs)
    ia, la, na, ta = walk(a)
    ib, lb, nb, tb = walk(b)
    shared = sorted((ia[k], ib[k]) for k in ia.keys() & ib.keys())
    ra, rb = str(a.resolve()) + '/', str(b.resolve()) + '/'
    b_into_a = [l for l in lb if l[1].startswith(ra)]
    a_into_b = [l for l in la if l[1].startswith(rb)]
    out_of_tree_b = [l for l in lb if not l[1].startswith(rb)]
    report.append(dict(model=r['model'], dataset=r['dataset'], condition=r['evaluation_condition'], A=runs[0], B=runs[1],
                       files_A=na, files_B=nb, shared_inodes=len(shared), shared_examples=shared[:5],
                       symlinks_B_into_A=b_into_a[:5], n_symlinks_B_into_A=len(b_into_a), symlinks_A_into_B=len(a_into_b),
                       symlinks_B_out_of_tree=len(out_of_tree_b), out_of_tree_examples_B=out_of_tree_b[:4],
                       mtime_A=ta, mtime_B=tb, interp_A=interp(a), interp_B=interp(b)))
out.write_text(json.dumps(report, indent=1, default=str) + '\n')
for x in report:
    print(f"{x['model']:9} {x['dataset'][:24]:24} {x['condition'][:22]:22} files {x['files_A']:6}/{x['files_B']:6} "
          f"shared_inodes={x['shared_inodes']} B->A links={x['n_symlinks_B_into_A']} A->B={x['symlinks_A_into_B']} "
          f"B out-of-tree links={x['symlinks_B_out_of_tree']}")
