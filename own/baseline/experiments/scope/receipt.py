"""Seal or verify the published study and optional private inference evidence."""
import argparse
from pathlib import Path
from .common import ROOT, read, save, sha

PRIVATE = {'asr', 'events', 'frontend', 'spatial'}

def sources():
    stable = list(Path('experiments/scope').glob('*.py'))
    stable += list(Path('configs/scope').glob('*.json'))
    stable += list(Path('results/figures').glob('scope_gain_damage_compute.*'))
    stable += list(Path('results/observations').glob('scope_feasibility.*'))
    stable += [Path('scripts/scope_feasibility.sh'), Path('experiments/scope/README.md'), ROOT/'.gitignore']
    private = []
    for p in ROOT.rglob('*'):
        if p.suffix not in {'.json', '.csv', '.npz', '.log'} or p.name == 'receipt.json':
            continue
        subgroup = p.relative_to(ROOT).parts[0]
        (private if subgroup in PRIVATE or p.name=='case_records.json' else stable).append(p)
    return sorted(stable), sorted(private)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--seal', action='store_true')
    parser.add_argument('--private', action='store_true')
    args = parser.parse_args()
    receipt_path = ROOT/'receipt.json'
    if args.seal:
        stable, private = sources()
        save(receipt_path, dict(public={str(p):sha(p) for p in stable},
             local={str(p):sha(p) for p in private}, original_baseline=read(ROOT/'protocol.json')['baseline']))
    receipt=read(receipt_path)
    files=receipt['public'] | (receipt['local'] if args.private else {})
    bad=[p for p,h in files.items() if not Path(p).is_file() or sha(p)!=h]
    if bad:
        raise SystemExit('Missing or changed files: '+', '.join(bad))
    print('Verified', len(files),'files by SHA-256.')

if __name__=='__main__':
    main()
