"""CF7 materiality: the release has no scoring command for NOTSOFAR-1, MSDWild and VoxConverse; the runs score them like AMI and
AliMeeting (dscore, collar 0, overlap scored, no UEM = dscore's per-file union extent of reference and system). Re-score the stored
batch-32 RTTMs of installation A with a whole-recording UEM [0, frames/16000] (the CHiME-8 data generation writes such a UEM,
chime_utils/dgen/notsofar1.py:252-304) and compare. Usage: <python with numpy/scipy> -I phase2_uem_check.py <artifacts> <out dir> <out.json>"""
import json, os, subprocess, sys
from pathlib import Path

root, work, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3])
DS = root / 'src/diarizen/dscore'
res = {}
for corpus in ('nsf', 'msdwild', 'voxconverse'):
    if corpus == 'voxconverse':
        rows = json.loads((root / 'data/voxconverse/manifest.json').read_text())
    else:
        rows = json.loads((root / 'data/diarization-benchmarks' / corpus / 'manifest.json').read_text())
    uem = work / f'uem-{corpus}.uem'
    uem.write_text(''.join(f"{r['uid']} 1 0.000 {r['frames'] / 16000:.3f}\n" for r in rows))
    for model in ('diarizen', 'diarizen-v2'):
        folder = root / 'outputs' / f'{model}-b32-{corpus}'
        ref = {'nsf': root / 'data/diarizen-nsf-reference/rttm', 'msdwild': root / 'data/diarization-benchmarks/msdwild/rttm',
               'voxconverse': folder / 'reference.txt'}[corpus]
        cmd = [sys.executable, str(DS / 'score.py'), '-u', str(uem), '-r', str(ref), '-s', *map(str, sorted(folder.glob('*.rttm'))),
               '--collar', '0', '--n_digits', '15']
        done = subprocess.run(cmd, capture_output=True, text=True, cwd=DS, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1'))
        with_uem = float(next(l for l in done.stdout.splitlines() if l.startswith('*** OVERALL')).split()[3]) if done.returncode == 0 else None
        stored = float(next(l for l in (folder / 'dscore.txt').read_text().splitlines() if l.startswith('*** OVERALL')).split()[3])
        res[f'{model}/{corpus}'] = dict(no_uem_stored=stored, whole_recording_uem=with_uem,
                                        difference=None if with_uem is None else with_uem - stored, stderr=done.stderr[-300:])
        print(model, corpus, res[f'{model}/{corpus}'], flush=True)
out.write_text(json.dumps(res, indent=1))
