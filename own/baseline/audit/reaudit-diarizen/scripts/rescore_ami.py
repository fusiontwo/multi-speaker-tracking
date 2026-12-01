"""Finished batch-32 DiariZen folders: coverage, input hashes, record consistency, re-score with the release's dscore (CPU,
collar 0, overlap scored, no UEM as recipes/diar_ssl/run_stage.sh:88-91) and with an own exact continuous-time DER.
Usage: <python with numpy/scipy/tabulate> -I rescore_ami.py <artifacts> <out.json> <folder> [<folder> ...]"""
import hashlib, io, json, os, runpy, sys, contextlib
from collections import defaultdict
from pathlib import Path
from scipy.optimize import linear_sum_assignment
import numpy as np
root, out = Path(sys.argv[1]), Path(sys.argv[2])
folders = [Path(f) for f in sys.argv[3:]]
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
DS = root / 'src/diarizen/dscore'
def dscore(ref, hyps):
    sys.path.insert(0, str(DS))
    argv, sys.argv = sys.argv, ['score.py', '-r', str(ref), '-s', *map(str, hyps), '--collar', '0', '--n_digits', '15']
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            runpy.run_path(str(DS / 'score.py'), run_name='__main__')
    finally:
        sys.argv = argv; sys.path.remove(str(DS))
    text = buf.getvalue()
    line = next(l for l in text.splitlines() if 'OVERALL' in l)
    return text, float(line.split()[3])
def load(paths):
    turns = defaultdict(list)
    for p in paths:
        for l in Path(p).read_text().splitlines():
            f = l.split()
            if f and f[0] == 'SPEAKER':
                s, d = float(f[3]), float(f[4])
                if d > 0:
                    turns[f[1]].append((s, s + d, f[7]))
    return turns
def der(ref, hyp):
    tot = miss = fa = conf = 0.0
    for uri in sorted(set(ref) | set(hyp)):
        R, H = ref.get(uri, []), hyp.get(uri, [])
        lo = min(t[0] for t in R + H); hi = max(t[1] for t in R + H)   # dscore gen_uem: union extent of ref and sys
        pts = sorted({lo, hi, *[t[0] for t in R + H], *[t[1] for t in R + H]})
        rs = sorted({t[2] for t in R}); hs = sorted({t[2] for t in H})
        ri = {s: i for i, s in enumerate(rs)}; hi_ = {s: i for i, s in enumerate(hs)}
        segs = []
        # active sets per elementary segment
        evr = defaultdict(list); evh = defaultdict(list)
        for s, e, k in R: evr[s].append((k, 1)); evr[e].append((k, -1))
        for s, e, k in H: evh[s].append((k, 1)); evh[e].append((k, -1))
        cr = defaultdict(int); ch = defaultdict(int)
        O = np.zeros((len(rs), len(hs)))
        for a, b in zip(pts[:-1], pts[1:]):
            for k, v in evr.get(a, []): cr[k] += v
            for k, v in evh.get(a, []): ch[k] += v
            A = [k for k, v in cr.items() if v > 0]; B = [k for k, v in ch.items() if v > 0]
            d = b - a
            segs.append((d, A, B))
            for x in A:
                for y in B:
                    O[ri[x], hi_[y]] += d
        mapping = {}
        if len(rs) and len(hs):
            r_i, c_i = linear_sum_assignment(-O)
            mapping = {rs[i]: hs[j] for i, j in zip(r_i, c_i) if O[i, j] > 0}
        for d, A, B in segs:
            tot += d * len(A); miss += d * max(0, len(A) - len(B)); fa += d * max(0, len(B) - len(A))
            correct = sum(1 for x in A if mapping.get(x) in B)
            conf += d * (min(len(A), len(B)) - correct)
    return dict(DER=100 * (miss + fa + conf) / tot, miss=100 * miss / tot, fa=100 * fa / tot, conf=100 * conf / tot, ref_speech=tot)
res = {}
for folder in folders:
    command = json.loads((folder / 'command.json').read_text())
    mode = command[3]
    assert mode in ('sdm', 'alimeeting'), 'phase 1: AMI and AliMeeting only'
    corpus = {'sdm': 'AMI', 'alimeeting': 'AliMeeting'}[mode]
    ref = root / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test' / corpus / 'rttm'
    if mode == 'sdm':
        roster = sorted((root / 'src/pyami/lists/test.meetings.txt').read_text().split())
        manifest = {r['session']: dict(r, path=root / 'data/ami' / r['file']) for r in json.loads((root / 'data/ami/manifest.json').read_text()) if r['channel'] == 'sdm'}
    else:
        roster = sorted(l.split()[0] for l in (ref.with_name('wav.scp')).read_text().splitlines())
        manifest = {}
        for r in json.loads((root / 'data/alimeeting/manifest.json').read_text())['files']:
            if r['member'].startswith('Test_Ali/Test_Ali_far/audio_dir/'):
                uri = Path(r['member']).stem
                path = root / 'data/alimeeting' / r['file']
                manifest[uri] = dict(r, path=path, sha256=sha(path))
    recs = json.loads((folder / 'recordings.json').read_text())
    hyps = sorted(folder.glob('*.rttm'))
    problems = []
    if sorted(r['uri'] for r in recs) != roster or len(recs) != len({r['uri'] for r in recs}):
        problems.append('recordings.json is not the roster once each')
    if sorted(p.stem for p in hyps) != roster:
        problems.append('RTTM set is not the roster')
    for r in recs:
        f = manifest[r['uri']]['path']
        if mode == 'sdm' and not f.name.endswith('.Array1-01.wav'): problems.append(f'{r["uri"]}: not Array1-01')
        if mode == 'alimeeting' and f.name != r['uri'] + '.flac': problems.append(f'{r["uri"]}: wrong file')
        if r['input_sha256'] != manifest[r['uri']]['sha256'] or sha(f) != r['input_sha256']: problems.append(f'{r["uri"]}: input hash')
        if sha(folder / (r['uri'] + '.rttm')) != r['output_sha256']: problems.append(f'{r["uri"]}: output hash')
        uris = {l.split()[1] for l in (folder / (r['uri'] + '.rttm')).read_text().splitlines() if l.strip()}
        if uris != {r['uri']}: problems.append(f'{r["uri"]}: URI field {uris}')
    others = sorted(p.name for p in folder.iterdir() if p.suffix != '.rttm')
    text, official = dscore(ref, hyps)
    stored = next(float(l.split()[3]) for l in (folder / 'dscore.txt').read_text().splitlines() if 'OVERALL' in l)
    own = der(load([ref]), load(hyps))
    res[folder.name] = dict(command=command, batch_override='--diarizen-batch' in command, recordings=len(recs), devices=sorted({r['device'] for r in recs}),
                            torch=sorted({r['torch'] for r in recs}), problems=problems, other_files=others,
                            dscore_rescored=official, dscore_stored=stored, dscore_equal=official == stored,
                            dscore_text_equal=text == (folder / 'dscore.txt').read_text(), own_exact=own, own_minus_dscore=own['DER'] - official)
    print(folder.name, json.dumps({k: v for k, v in res[folder.name].items() if k != 'command'}))
json.dump(res, open(out, 'w'), indent=1)
