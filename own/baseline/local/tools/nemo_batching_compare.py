"""Nemotron: per-meeting comparison of the card batching (default max_batch_dur) and ours (3000) on a session subset, and of both
with the stored full-corpus run, over each meeting's own frames (the official export pads every meeting to its batch's longest).

    env/nemotron-official-cu13/bin/python -I tools/nemo_batching_compare.py
"""
import json, sys, torch
from pathlib import Path
R = Path('/home/yereum/speech-official-XyMSS1/outputs')
def load(folder):
    p = R/folder/'predictions.pt'
    if not p.is_file():
        import subprocess, os
        t = Path(f'/tmp/nemo-control-{os.getuid()}-{folder}.pt')
        if not t.is_file(): subprocess.run(['zstd', '-q', '-d', '-f', str(R/folder/'predictions.pt.zst'), '-o', str(t)], check=True)
        p = t
    x = torch.load(p, map_location='cpu', weights_only=False)
    return dict(zip(x['metadata']['recording_ids'], x['predictions']))
dur = {Path(json.loads(l)['audio_filepath']).stem: json.loads(l)['duration'] for l in (R/'nemo-official-cu13-sdm-30.4/audio.jsonl').read_text().splitlines()}
full, lit, rep = (load(f) for f in ('nemo-official-cu13-sdm-30.4', 'nemo-official-cu13-sdm-30.4-literal-subset4', 'nemo-official-cu13-sdm-30.4-repeat-subset4'))
out = {}
for s in lit:
    n = min(int(round(dur[s] * 100)), full[s].shape[1], lit[s].shape[1], rep[s].shape[1])
    a, b, c = (t[0, :n].float() for t in (full[s], lit[s], rep[s]))
    tail = {k: float(t[0, n:].abs().max()) if t.shape[1] > n else 0.0 for k, t in (('full', full[s]), ('literal', lit[s]), ('repeat', rep[s]))}
    pair = lambda x, y: dict(bitwise=bool(torch.equal(x, y)), max_abs=float((x - y).abs().max()), decisions_changed=int(((x > 0.5) != (y > 0.5)).sum()), frames=n)
    out[s] = dict(shapes=[list(t.shape) for t in (full[s], lit[s], rep[s])], literal_vs_repeat=pair(b, c), repeat_vs_full=pair(c, a), literal_vs_full=pair(b, a), padding_max=tail)
print(json.dumps(out, indent=1))
