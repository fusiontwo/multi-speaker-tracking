"""Read-only: track master_evaluation.csv rows of the three diarization models across git commits.

Uses only `git log` / `git show` (read-only). Writes nothing except stdout.
"""
import csv
import io
import subprocess
import sys

REPO = '/home/yereum/proj/multi-speaker'
PATHS = ['own/baseline/master_evaluation.csv']
MODELS = {'community', 'diarizen', 'lseend'}


def git(*args):
    return subprocess.run(['git', '-C', REPO, *args], check=True, capture_output=True).stdout


def rows_at(commit, path):
    try:
        data = git('show', f'{commit}:{path}').decode()
    except subprocess.CalledProcessError:
        return None
    return list(csv.DictReader(io.StringIO(data)))


def key(r):
    return (r.get('condition_id'), r.get('metric'))


def fmt(x):
    try:
        return f'{float(x):.4f}'
    except Exception:
        return x or '-'


def main():
    commits = git('log', '--reverse', '--format=%h %ci', '--', *PATHS).decode().split('\n')
    commits = [c for c in commits if c.strip()]
    prev = {}
    for line in commits:
        c, date = line.split(' ', 1)
        rows = rows_at(c, PATHS[0])
        if rows is None:
            continue
        cur = {}
        for r in rows:
            if r.get('model') in MODELS:
                cur[key(r)] = r
        changes = []
        for k, r in cur.items():
            p = prev.get(k)
            sig = (r.get('status'), fmt(r.get('environment_a_score')), fmt(r.get('environment_b_score')),
                   r.get('allowed_tolerance'), r.get('published_score'))
            if p is None:
                if r.get('status') not in ('BLOCKED_ACCESS', 'BLOCKED_ASSET'):
                    changes.append(f'  NEW {k[0]} {r.get("dataset")} [{r.get("evaluation_condition")[:40]}] {k[1]} pub={r.get("published_score")} A={fmt(r.get("environment_a_score"))} B={fmt(r.get("environment_b_score"))} tol={r.get("allowed_tolerance")} status={r.get("status")}')
            else:
                psig = (p.get('status'), fmt(p.get('environment_a_score')), fmt(p.get('environment_b_score')),
                        p.get('allowed_tolerance'), p.get('published_score'))
                if sig != psig:
                    changes.append(f'  CHG {k[0]} {r.get("dataset")} [{r.get("evaluation_condition")[:40]}] {k[1]}: '
                                   f'status {psig[0]}->{sig[0]} A {psig[1]}->{sig[1]} B {psig[2]}->{sig[2]} '
                                   f'tol {psig[3]}->{sig[3]} pub {psig[4]}->{sig[4]}')
        for k in prev:
            if k not in cur:
                changes.append(f'  DEL {k}')
        if changes:
            print(f'== {c} {date}')
            print('\n'.join(changes))
        prev = cur


if __name__ == '__main__':
    main()
