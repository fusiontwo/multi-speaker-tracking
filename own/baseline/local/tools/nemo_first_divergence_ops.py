"""Nemotron: the first operation whose output differs between the release's two pinned stacks, on identical input.

    python3 tools/nemo_first_divergence_ops.py RUN SESSION [--seconds 30.4]

RUN is a scored cu13 run (for example nemo-official-cu13-sdm-30.4).  Its stored command (the card's arguments) is run
unchanged with the official e2e_diarize_speech.py in env/nemotron-official-cu13 and env/nemotron-official-cu12 on a manifest
holding only SESSION, cut to its first SECONDS through the manifest's duration field (30.4 s = one 27.2 s chunk plus the
3.2 s right context, so speaker cache and FIFO are still empty).  A global module forward hook
(torch.nn.modules.module.register_module_forward_hook, installed through a sitecustomize module on PYTHONPATH; nothing in
the official code changes) records, for every module call, the class, the bytes digest of its tensor inputs and its tensor
outputs.  The two call sequences are then compared: the first call whose inputs are bitwise equal but whose outputs differ is
the first differing operation; the growth of the difference is reported at every later call.  Both runs take the large GPU
lease.  Writes evidence/inputs/nemotron-first-divergence-ops-<RUN>-<SESSION>.json.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
HOOK = r'''
import atexit, hashlib, os, torch
from torch.nn.modules.module import register_module_forward_hook
calls, out = [], os.environ['NEMO_HOOK_OUT']
def tensors(x):
    if torch.is_tensor(x): return [x]
    if isinstance(x, (list, tuple)): return [t for e in x for t in tensors(e)]
    if isinstance(x, dict): return [t for e in x.values() for t in tensors(e)]
    return []
def digest(ts):
    h = hashlib.sha256()
    for t in ts:
        t = t.detach()
        h.update(f'{t.dtype}{tuple(t.shape)}'.encode())
        h.update(t.contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b'')
    return h.hexdigest()
def hook(module, args, output):
    if torch.compiler.is_compiling():  # calls traced by torch.compile (flex_attention) are recorded when they execute, not here
        return
    ins, outs = tensors(args), tensors(output)
    if any(type(t) is not torch.Tensor and not isinstance(t, torch.nn.Parameter) for t in ins + outs):
        return
    calls.append(dict(index=len(calls), cls=type(module).__name__, input_digest=digest(ins), output_digest=digest(outs),
                      outputs=[t.detach().cpu().clone() for t in outs]))
register_module_forward_hook(hook)
atexit.register(lambda: torch.save(calls, out))
'''
COMPARE = r'''
import json, sys, torch
a, b = (torch.load(p, map_location='cpu', weights_only=False) for p in sys.argv[1:3])
rows, first = [], None
for x, y in zip(a, b):
    assert x['cls'] == y['cls'], (x['index'], x['cls'], y['cls'])
    same_in, same_out = x['input_digest'] == y['input_digest'], x['output_digest'] == y['output_digest']
    diff = None
    if not same_out and all(s.shape == t.shape for s, t in zip(x['outputs'], y['outputs'])) and x['outputs']:
        diff = max(float((s.float() - t.float()).abs().max()) for s, t in zip(x['outputs'], y['outputs']))
        frac = sum(int((s != t).sum()) for s, t in zip(x['outputs'], y['outputs'])) / max(1, sum(s.numel() for s in x['outputs']))
    row = dict(index=x['index'], cls=x['cls'], shapes=[list(s.shape) for s in x['outputs']], dtype=[str(s.dtype) for s in x['outputs']],
               inputs_equal=same_in, outputs_equal=same_out, max_abs_difference=diff, fraction_elements_different=None if diff is None else frac)
    rows.append(row)
    if first is None and same_in and not same_out:
        first = row
print(json.dumps(dict(calls=[len(a), len(b)], first_differing_operation=first,
                      first_call_with_any_difference=next((r for r in rows if not r['outputs_equal']), None), calls_detail=rows)))
'''
parser = argparse.ArgumentParser()
parser.add_argument('run')
parser.add_argument('session')
parser.add_argument('--seconds', type=float, default=30.4)
args = parser.parse_args()
source = root/'outputs'/args.run
command = json.loads((source/'command.json').read_bytes())
line, = [json.loads(l) for l in (source/'audio.jsonl').read_text().splitlines() if Path(json.loads(l)['audio_filepath']).stem == args.session]
work = root/'outputs'/f'nemo-first-divergence-{args.run}-{args.session}'
(work/'hook').mkdir(parents=True, exist_ok=True)
(work/'hook/sitecustomize.py').write_text(HOOK)
line.update(audio_filepath=str(Path(line['audio_filepath']).resolve()), duration=args.seconds)
(work/'audio.jsonl').write_text(json.dumps(line)+'\n')
dumps = {}
for stack in ('cu13', 'cu12'):
    python = root/f'env/nemotron-official-{stack}/bin/python'
    out = work/stack
    out.mkdir(exist_ok=True)
    argv = [str(python), command[1]]
    for arg in command[2:]:
        key = arg.split('=', 1)[0]
        if key == 'dataset_manifest':
            arg = f'dataset_manifest={work/"audio.jsonl"}'
        elif key in ('out_rttm_dir', 'out_preds_tensors'):
            arg = f'{key}={out/("rttm" if key == "out_rttm_dir" else "predictions.pt")}'
        argv.append(arg)
    dumps[stack] = out/'calls.pt'
    if not dumps[stack].is_file():
        env = dict(os.environ, PYTHONPATH=str(work/'hook'), NEMO_HOOK_OUT=str(dumps[stack]), HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1')
        with (out/'log.txt').open('w') as log:
            subprocess.run(['flock', str(root/'large-gpu.lock'), *argv], cwd=out, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
python = root/'env/nemotron-official-cu13/bin/python'
result = json.loads(subprocess.check_output([str(python), '-c', COMPARE, str(dumps['cu13']), str(dumps['cu12'])], text=True))
result.update(run=args.run, session=args.session, seconds=args.seconds, command=command[2:],
              stacks={s: subprocess.check_output([str(root/f'env/nemotron-official-{s}/bin/python'), '-c',
                                                  'import torch;print(torch.__version__, torch.version.cuda, torch.backends.cudnn.version())'], text=True).strip()
                      for s in ('cu13', 'cu12')},
              tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
target = base/'evidence/inputs'/f'nemotron-first-divergence-ops-{args.run}-{args.session}.json'
target.write_text(json.dumps(result, indent=1)+'\n')
first = result['first_differing_operation']
print('calls', result['calls'], 'first differing operation', first and {k: first[k] for k in ('index', 'cls', 'shapes', 'max_abs_difference', 'fraction_elements_different')})
