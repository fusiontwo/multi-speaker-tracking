"""Cross-check: re-score every stored per-session ref.json / tcp_wer_hyp.json of A and B with meeteval (the official scorer)."""
import sys
sys.dont_write_bytecode = True
import json
from pathlib import Path
import meeteval
OUT = Path('/home/yereum/speech-official-XyMSS1/outputs')
res = {'meeteval': meeteval.__version__ if hasattr(meeteval, '__version__') else 'unknown'}
for k in ['lsmix-1', 'lsmix-2', 'lsmix-3']:
    for role in ['primary', 'independent']:
        folder = OUT/f'dixtral-asr-torch210-{k}-{role}'
        e = n = s = 0
        for g in sorted(folder.glob('group-*')):
            att, = [a for a in sorted(g.glob('attempt-*')) if (a/'completed.json').is_file()]
            for d in sorted(att.glob('decode/*/0/wer/*')):
                r = meeteval.wer.cpwer(reference=meeteval.io.load(d/'ref.json'), hypothesis=meeteval.io.load(d/'tcp_wer_hyp.json'))
                (v,) = r.values()
                e += v.errors
                n += v.length
                s += 1
        res[f'{k}-{role}'] = dict(sessions=s, errors=e, length=n, cpWER_percent=100*e/n)
        print(k, role, res[f'{k}-{role}'], flush=True)
Path(sys.argv[1]).write_text(json.dumps(res, indent=1)+'\n')
