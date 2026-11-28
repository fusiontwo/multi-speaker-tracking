"""Re-score the stored (batch-4) outputs of the withdrawn RAMC and AISHELL-4 conditions with the release's dscore against the
reference each runner used, to confirm the recorded non-PASS values. Usage: <python> -I rescore_withdrawn.py <artifacts> <out.json>"""
import contextlib, io, json, runpy, sys
from pathlib import Path
root, out = Path(sys.argv[1]), Path(sys.argv[2])
DS = root / 'src/diarizen/dscore'
def dscore(ref, hyps):
    sys.path.insert(0, str(DS)); argv = sys.argv
    sys.argv = ['score.py', '-r', str(ref), '-s', *map(str, hyps), '--collar', '0', '--n_digits', '15']
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            runpy.run_path(str(DS / 'score.py'), run_name='__main__')
    finally:
        sys.argv = argv; sys.path.remove(str(DS))
    return float(next(l for l in buf.getvalue().splitlines() if 'OVERALL' in l).split()[3])
refs = dict(ramc=root / 'data/diarization-benchmarks/ramc/rttm', aishell4=root / 'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AISHELL4/rttm')
pub = {('diarizen', 'ramc'): 11.0, ('diarizen-v2', 'ramc'): 11.0, ('diarizen', 'aishell4'): 9.8, ('diarizen-v2', 'aishell4'): 10.1}
res = {}
for name in ['diarizen-ramc', 'diarizen-independent-ramc', 'diarizen-v2-ramc', 'diarizen-v2-independent-ramc', 'diarizen-independent-aishell4',
             'diarizen-v2-aishell4-sox', 'diarizen-v2-independent-aishell4']:
    f = root / 'outputs' / name; cmd = json.loads((f / 'command.json').read_text())
    hyps = sorted(f.glob('*.rttm')); v = dscore(refs[cmd[3]], hyps)
    stored = float(next(l for l in (f / 'dscore.txt').read_text().splitlines() if 'OVERALL' in l).split()[3])
    res[name] = dict(command=cmd[2:], recordings=len(hyps), rescored=v, stored=stored, published=pub[(cmd[2], cmd[3])],
                     abs_diff=abs(v - pub[(cmd[2], cmd[3])]), inside_0_10=abs(v - pub[(cmd[2], cmd[3])]) <= 0.10)
    print(name, res[name])
json.dump(res, open(out, 'w'), indent=1)
