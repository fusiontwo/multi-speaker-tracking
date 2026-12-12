"""Nemotron controls on the release's pinned stack (PROTOCOL.md "Nemotron literal card command and repeatability").

    python3 tools/nemo_official_controls.py literal|repeat RUN [RUN ...]

literal: re-run the stored command of RUN with the card's argument set (README.md:192-205): the project-added
         max_batch_dur=3000 and ignore_overlap=false are removed, so the script defaults apply (36000, False);
         chunk_left_context=0 is kept because the tensor export needs it.  repeat: re-run the stored command unchanged.
Both write a new folder <RUN>-<mode>, take the large-GPU lease, score with recipes/nemo_score.py in the same environment,
and compare the official prediction tensors with RUN session by session (bitwise, then max abs difference and >0.5
decisions).  Writes evidence/inputs/nemo-official-control-<mode>-<RUN>.json.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
mode, runs = sys.argv[1], sys.argv[2:]
assert mode in ('literal', 'repeat') and runs
# NEMO_CONTROL_SESSIONS=EN2002a,ES2004a,...: run the control on these sessions only (folder <RUN>-<mode>-subset<N>), for the
# batching test of max_batch_dur where the card's value cannot hold every session of the corpus in GPU memory at once
SUBSET = [x for x in os.environ.get('NEMO_CONTROL_SESSIONS', '').split(',') if x]
# chunk_left_context stays: with out_preds_tensors set, the official script needs an int there (sortformer_utils.py:319 raises
# on the default None); 0 is the checkpoint's value.  The card's command does not save tensors.
DROP = ('max_batch_dur=', 'ignore_overlap=')
COMPARE = r'''
import json, sys, torch
a = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
b = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
def items(x):
    ids = x.get("metadata", {}).get("recording_ids") if isinstance(x, dict) else None
    x = x.get("predictions", x) if isinstance(x, dict) else x  # official export: {"metadata": ..., "predictions": ...}
    if ids: return dict(zip(ids, x))  # compare by recording, so a session subset lines up with the full run
    if isinstance(x, dict): return dict(x)
    return dict(enumerate(x))
ia, ib = items(a), items(b)
out = []
for ka, kb, va, vb in ((k, k, ia[k], ib[k]) for k in ia if k in ib):
    va, vb = torch.as_tensor(va).float(), torch.as_tensor(vb).float()
    same_shape = tuple(va.shape) == tuple(vb.shape)
    entry = dict(key=str(ka), shape=list(va.shape), same_shape=same_shape)
    if same_shape:
        entry.update(bitwise=bool(torch.equal(va, vb)), max_abs=float((va - vb).abs().max()) if va.numel() else 0.0,
                     decisions_changed=int(((va > 0.5) != (vb > 0.5)).sum()))
    out.append(entry)
print(json.dumps(dict(entries=len(out), all_bitwise=all(e.get("bitwise") for e in out), sessions=out)))
'''


def predictions(folder):
    plain = folder/'predictions.pt'
    if plain.is_file():
        return plain
    packed = folder/'predictions.pt.zst'
    target = Path('/tmp')/f'nemo-control-{os.getuid()}-{folder.name}.pt'
    if not target.is_file():
        subprocess.run(['zstd', '-q', '-d', '-f', str(packed), '-o', str(target)], check=True)
    return target


for run in runs:
    source = root/'outputs'/run
    command = json.loads((source/'command.json').read_bytes())
    python = Path(command[0])
    dest = root/'outputs'/(f'{run}-{mode}' + (f'-subset{len(SUBSET)}' if SUBSET else ''))
    if not (dest/('predictions.pt' if SUBSET else 'score.json')).is_file():  # a subset is compared, not scored
        if dest.exists():
            shutil.rmtree(dest)  # an interrupted control of this tool; never a scored folder
        dest.mkdir()
        for item in source.iterdir():
            if (item.suffix == '.wav' or item.is_symlink()) and (not SUBSET or item.stem in SUBSET):
                (dest/item.name).symlink_to(os.readlink(item) if item.is_symlink() else item)
        rows = [json.loads(line) for line in (source/'audio.jsonl').read_text().splitlines()]
        rows = [r for r in rows if not SUBSET or Path(r['audio_filepath']).stem in SUBSET]
        assert not SUBSET or len(rows) == len(SUBSET)
        with (dest/'audio.jsonl').open('w') as stream:
            for row in rows:
                row['audio_filepath'] = str(dest/Path(row['audio_filepath']).name)
                stream.write(json.dumps(row)+'\n')
        argv = [str(python), command[1]]
        for arg in command[2:]:
            if mode == 'literal' and arg.startswith(DROP):
                continue
            arg = arg.replace(str(source), str(dest))
            argv.append(arg)
        (dest/'command.json').write_text(json.dumps(argv, indent=2)+'\n')
        env = dict(os.environ, HF_HUB_OFFLINE='1', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
        with (root/'logs'/f'{dest.name}.log').open('a') as log:
            # literal: the default max_batch_dur 36000 batches every AMI session together, so it runs alone (both leases)
            leases = ['flock', str(root/'large-gpu.lock')] + (['flock', str(root/'dicow-second-gpu.lock')] if mode == 'literal' else [])
            subprocess.run([*leases, sys.executable, str(base/'recipes/scheduled_gpu.py'), *argv],
                           cwd=dest, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            if not SUBSET:
                subprocess.run([str(python), str(base/'recipes/nemo_score.py'), str(dest)], cwd=base, env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True)
    comparison = json.loads(subprocess.check_output([str(python), '-c', COMPARE, str(predictions(source)), str(predictions(dest))], text=True))
    first, second = (json.loads((f/'score.json').read_bytes()) if (f/'score.json').is_file() else {'DER_percent': float('nan')} for f in (source, dest))
    rttm_same = sum((source/'rttm'/p.name).read_bytes() == p.read_bytes() for p in (dest/'rttm').glob('*.rttm'))
    result = dict(mode=mode, run=run, control=dest.name, python=str(python), dropped_arguments=list(DROP) if mode == 'literal' else [],
                  scores=dict(stored=first, control=second), rttm_byte_identical=[rttm_same, len(list((dest/'rttm').glob('*.rttm')))],
                  predictions=comparison, tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    result['sessions'] = SUBSET or None
    (base/'evidence/inputs'/f'nemo-official-control-{dest.name}.json').write_text(json.dumps(result, indent=2, sort_keys=True)+'\n')
    print(run, mode, 'all bitwise', comparison['all_bitwise'], 'rttm identical', result['rttm_byte_identical'],
          'DER', round(first['DER_percent'], 4), '->', round(second['DER_percent'], 4), flush=True)
